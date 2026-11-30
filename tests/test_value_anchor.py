"""Return semantics, actor preservation and isolated critic initialization."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from algorithms.value_anchor import (
    bootstrapped_returns,
    collect_value_data,
    fit_value,
    matched_budget,
    model_digest,
    pretrain_value,
)


def test_returns_do_not_cross_reset_and_use_real_timeout_bootstrap():
    rewards = torch.tensor([[1.0], [1.0], [100.0], [100.0]])
    terminated = torch.tensor([[False], [False], [False], [True]])
    truncated = torch.tensor([[False], [True], [False], [False]])
    values = torch.tensor([[2.0], [10.0], [4.0], [999.0]])
    target = bootstrapped_returns(rewards, terminated, truncated, values, 0.9)
    torch.testing.assert_close(target[:, 0], torch.tensor([10.0, 10.0, 190.0, 100.0]))
    finite = bootstrapped_returns(rewards, terminated, truncated, values, 0.9, finite_horizon=True)
    torch.testing.assert_close(finite[:, 0], torch.tensor([1.9, 1.0, 190.0, 100.0]))


def test_natural_failure_dominates_timeout_and_last_open_segment_bootstraps():
    rewards = torch.ones(2, 2)
    term = torch.tensor([[True, False], [False, False]])
    trunc = term.clone()
    values = torch.ones(2, 2) * 10
    result = bootstrapped_returns(rewards, term, trunc, values, 0.5)
    torch.testing.assert_close(result, torch.tensor([[1.0, 4.0], [6.0, 6.0]]))
    with pytest.raises(ValueError):
        bootstrapped_returns(rewards, term, trunc, values * float("nan"), 0.5)


class TinyModel(torch.nn.Module):
    is_recurrent = False
    obs_groups = ["critic"]

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.register_buffer("scalar", torch.tensor(0))

    def forward(self, obs, stochastic_output=False):
        prediction = self.linear(obs["critic"])
        return prediction + torch.randn_like(prediction) * 0.1 if stochastic_output else prediction


class ResetEnv:
    """Unit-test state machine only, not robot dynamics or performance evidence."""

    num_envs, device = 2, "cpu"
    benchmark_spec = {"residual": {"enabled": True}, "action_scale": 1.0}
    action_manager = SimpleNamespace(total_action_dim=1)

    def __init__(self):
        self.cfg = SimpleNamespace(auto_reset=True, is_finite_horizon=False)
        self.common_step_counter = 0
        self.state = torch.zeros(2, 1)
        self.fail = False

    def reset(self, seed=None, env_ids=None):
        if seed is not None:
            torch.manual_seed(seed)
        self.state[slice(None) if env_ids is None else env_ids] = 0
        return {"critic": self.state.clone()}, {}

    def step(self, action):
        if self.fail:
            raise RuntimeError("injected collection failure")
        self.common_step_counter += 1
        self.state += 1
        self.last_projection = SimpleNamespace(residual_action=action)
        timeout = self.state[:, 0] >= 2
        if self.cfg.auto_reset:
            self.state[timeout] = 0
        return (
            {"critic": self.state.clone()},
            torch.ones(2),
            torch.zeros(2, dtype=torch.bool),
            timeout,
            {},
        )


def runner_stub():
    actor, critic, env = TinyModel(), TinyModel(), ResetEnv()
    with torch.no_grad():
        critic.linear.weight.fill_(1)
        critic.linear.bias.zero_()
    alg = SimpleNamespace(
        actor=actor,
        critic=critic,
        gamma=0.9,
        rnd=None,
        symmetry=None,
        learning_rate=0.05,
        max_grad_norm=1.0,
        storage=SimpleNamespace(step=0),
        optimizer=torch.optim.Adam([*actor.parameters(), *critic.parameters()]),
    )
    return SimpleNamespace(alg=alg, env=SimpleNamespace(unwrapped=env))


def test_collection_captures_terminal_observation_and_leaves_ppo_storage_empty():
    runner = runner_stub()
    actor_before = model_digest(runner.alg.actor)
    data = collect_value_data(runner, mode="base", steps=4, seed=1)
    assert data["next_values"][1].tolist() == [2.0, 2.0]  # reset observation would be zero
    assert data["metadata"]["residual_rms_rad"] == 0
    assert data["metadata"]["time_truncations"] == 4
    assert set(data["observations"].keys()) == {"critic"}
    assert "actions_log_prob" not in data
    assert runner.alg.storage.step == 0
    assert model_digest(runner.alg.actor) == actor_before
    assert runner.env.unwrapped.cfg.auto_reset
    assert runner.env.unwrapped.common_step_counter == 0
    assert torch.all(data["validation_mask"].reshape(4, 2)[:, 1])
    assert not torch.any(data["validation_mask"].reshape(4, 2)[:, 0])


def test_collection_restores_environment_after_exception():
    runner = runner_stub()
    runner.env.unwrapped.fail = True
    with pytest.raises(RuntimeError, match="injected"):
        collect_value_data(runner, mode="base", steps=4, seed=1)
    assert runner.env.unwrapped.cfg.auto_reset
    assert runner.alg.actor.training


def test_stochastic_initial_policy_is_not_mislabeled_as_base_data():
    runner = runner_stub()
    data = collect_value_data(runner, mode="initial", steps=4, seed=2)
    assert data["metadata"]["mode"] == "initial"
    assert data["metadata"]["residual_rms_rad"] > 0


def test_critic_fit_generalizes_on_disjoint_rows():
    model = TinyModel()
    x = torch.linspace(-1, 1, 100).unsqueeze(-1)
    obs = TensorDict({"critic": x}, batch_size=[100])
    targets = 2 * x[:, 0] + 1
    mask = torch.arange(100) % 5 == 0
    report = fit_value(
        model,
        obs,
        targets,
        updates=100,
        batch_size=32,
        learning_rate=0.05,
        max_grad_norm=5.0,
        seed=1,
        validation_mask=mask,
    )
    assert report["after"]["validation"]["mse"] < report["before"]["validation"]["mse"] * 0.01
    assert all(parameter.grad is None for parameter in model.parameters())


def test_pretraining_changes_critic_without_actor_or_ppo_optimizer_updates(tmp_path):
    runner = runner_stub()
    report = pretrain_value(
        runner, mode="base", steps=4, updates=5, batch_size=4, seed=1, output=tmp_path
    )
    assert report["actor_before_sha256"] == report["actor_after_sha256"]
    assert report["critic_before_sha256"] != report["critic_after_sha256"]
    assert report["ppo_optimizer_state_entries"] == 0
    assert report["ppo_storage_steps"] == 0
    assert (tmp_path / "value_anchor_data.pt").exists()


def test_shared_actor_critic_parameters_are_rejected():
    runner = runner_stub()
    runner.alg.critic = runner.alg.actor
    with pytest.raises(ValueError, match="separate"):
        collect_value_data(runner, mode="base", steps=4, seed=1)


def test_study_budget_matches_transitions_and_optimizer_counts():
    plan = matched_budget(50, 25, rollout_steps=8, num_envs=4, epochs=1, minibatches=1)
    assert plan["total_training_transitions"] == 1600
    assert plan["warm_vector_steps"] * 4 + plan["warm_joint_iterations"] * 8 * 4 == 1600
    assert (
        plan["warm_optimizer_steps"] + plan["warm_joint_iterations"]
        == plan["total_optimizer_steps"]
    )
    with pytest.raises(ValueError):
        matched_budget(25, 25, rollout_steps=8, num_envs=4, epochs=1, minibatches=1)


@pytest.mark.parametrize(
    "extra",
    [
        {"sensing": {"history_length": 2}},
        {"push_distribution": {"curriculum_steps": 100}},
    ],
)
def test_unsupported_temporal_profiles_and_changing_curriculum_fail_explicitly(extra):
    runner = runner_stub()
    runner.env.unwrapped.benchmark_spec = runner.env.unwrapped.benchmark_spec | extra
    with pytest.raises(ValueError):
        collect_value_data(runner, mode="base", steps=4, seed=1)


def test_initial_policy_collection_preserves_the_wrappers_action_clip():
    runner = runner_stub()
    runner.env.clip_actions = 0.01
    data = collect_value_data(runner, mode="initial", steps=4, seed=1)
    assert data["metadata"]["residual_rms_rad"] <= 0.01 + 1e-7
