"""Reward direction, terminal units and the non-jumping exploit."""

from types import SimpleNamespace

import pytest
import torch

from humanoid.minimal_rewards import failure_event, task_target, terms


def goal_env(kind, error, *, airborne=False):
    objective = SimpleNamespace(
        kind=kind,
        update=lambda: None,
        error=lambda: torch.tensor([error]),
        options={"reward_width": 0.2},
        airborne=torch.tensor([airborne]),
    )
    data = SimpleNamespace(root_pos_w=torch.tensor([[0.0, 0.0, 0.74]]))
    return SimpleNamespace(
        scene={
            "robot": SimpleNamespace(data=data),
            "feet_contact": SimpleNamespace(
                data=SimpleNamespace(in_contact=torch.ones(1, 2, dtype=torch.bool))
            ),
        },
        task_objective=objective,
        episode_length_buf=torch.tensor([100]),
        step_dt=0.02,
    )


def test_only_one_target_two_costs_and_one_failure_event():
    assert set(terms()) == {"task_target", "effort_cost", "slew_cost", "failure_event"}


def test_heading_is_dense_and_prefers_correct_orientation():
    correct = task_target(goal_env("heading", 0.0))
    turning = task_target(goal_env("heading", 1.5))
    opposite = task_target(goal_env("heading", torch.pi))
    assert correct > turning > opposite
    assert turning > 0.5


def test_standing_during_landing_phase_cannot_earn_jump_reward():
    assert task_target(goal_env("jump", 0.0)).item() == 0.0
    assert task_target(goal_env("jump", 0.0, airborne=True)).item() == 1.0
    env = goal_env("jump", 0.0, airborne=True)
    env.scene["feet_contact"].data.in_contact[:] = False
    assert task_target(env).item() == 0.0


@pytest.mark.parametrize("period", [0.01, 0.02, 0.04])
def test_terminal_event_has_same_penalty_at_different_control_periods(period):
    env = SimpleNamespace(
        step_dt=period, termination_manager=SimpleNamespace(terminated=torch.tensor([True, False]))
    )
    torch.testing.assert_close(failure_event(env) * period, torch.tensor([1.0, 0.0]))


def test_effort_cost_rejects_nonfinite_raw_values():
    # The manager would otherwise silently replace a NaN reward with zero.
    from humanoid.minimal_rewards import strict

    with pytest.raises(FloatingPointError):
        strict(lambda env: torch.tensor([float("nan")]))(SimpleNamespace(num_envs=1))
