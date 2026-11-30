"""Adversarial checks: ambiguous histories, false witnesses and costly choices."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from algorithms.recovery_adaptation import (
    HistoryPredictor,
    diagnose,
    evidence_tilt,
    history_features,
    select_intervention,
)
from humanoid.config import task_config, validate_task
from humanoid.disturbances import sample_push_plan


def test_history_has_no_future_information_and_never_crosses_reset():
    states = np.arange(12).reshape(6, 2)
    actions, context = np.ones((5, 1)), np.zeros((5, 1))
    x, y = history_features(states, actions, context, 2)
    altered = states.copy()
    altered[-1] = 1000
    xx, yy = history_features(altered, actions, context, 2)
    np.testing.assert_array_equal(x, xx)
    assert not np.array_equal(y[-1], yy[-1])
    with pytest.raises(ValueError):
        history_features(states[:-1], actions, context)


def model_problem(excited=True):
    rng = np.random.default_rng(23)
    x, cx = rng.uniform(-1, 1, (500, 3)), rng.uniform(-1, 1, (200, 3))
    coefficients = rng.normal(size=(3, 2))
    y, cy = x @ coefficients, cx @ coefficients
    actions = rng.uniform(-0.1, 0.1, (500, 2)) if excited else np.zeros((500, 2))
    return HistoryPredictor.fit(x, y, cx, cy, actions), cx, cy


def test_predictor_detects_mismatch_but_does_not_identify_its_cause():
    model, x, y = model_problem()
    assert model.assess(x, y)["status"] == "compatible"
    assert model.assess(x, y + 0.3)["status"] == "model_mismatch"
    report = diagnose(policy_success=False, model_status="model_mismatch")
    assert not report["dynamics_change_identified"]
    assert not report["physical_impossibility_claimed"]


def test_unexcited_or_out_of_coverage_history_abstains():
    model, x, y = model_problem(excited=False)
    assert model.assess(x, y)["status"] == "unknown"
    model, x, y = model_problem()
    assert model.assess(x * 100, y)["status"] == "unknown"


def test_policy_gap_and_model_mismatch_can_coexist():
    result = diagnose(policy_success=False, model_status="model_mismatch", same_budget_witness=True)
    assert set(result["signals"]) == {"model_mismatch", "policy_gap"}
    assert diagnose(policy_success=False, model_status="compatible")["signals"] == ["unknown"]
    result = diagnose(policy_success=False, model_status="compatible", expanded_budget_witness=True)
    assert result["signals"] == ["authority_candidate"]
    assert not result["physical_impossibility_claimed"]


def test_tilt_respects_kl_support_and_unknown_exploration():
    base = np.array([0.1, 0.2, 0.3, 0.4])
    q = evidence_tilt(base, [0, 0, 1, 0], [1, 0, 1, 0], kl_budget=0.1)
    assert q[0] > base[0]
    assert np.all(q >= 0.2 * base)
    assert np.sum(q * np.log(q / base)) <= 0.1 + 1e-12
    np.testing.assert_allclose(evidence_tilt(base, [0] * 4, [0] * 4), base)
    np.testing.assert_allclose(evidence_tilt(base, [0] * 4, [1] * 4, kl_budget=0), base, atol=1e-7)
    with pytest.raises(ValueError):
        evidence_tilt(base, [0] * 4, [float("nan")] * 4)


def test_cost_and_uncertainty_prevent_unjustified_interventions():
    result = select_intervention([0] * 10, {"train": {"success": [1] * 10, "extra_cost": 100}})
    assert result["selected"] == "abstain"
    result = select_intervention(
        [0] * 1000, {"train": {"success": [1] * 1000, "extra_cost": 0}}, independent_cases=True
    )
    assert result["selected"] == "train"
    assert (
        select_intervention([0] * 1000, {"train": {"success": [1] * 1000, "extra_cost": 0}})[
            "selected"
        ]
        == "abstain"
    )
    assert (
        select_intervention([1] * 1000, {"expand": {"success": [1] * 1000, "extra_cost": 0}})[
            "selected"
        ]
        == "abstain"
    )
    with pytest.raises(ValueError):
        select_intervention([0, 1], {"bad": {"success": [1], "extra_cost": 0}})


def test_evidence_sampler_uses_only_allowed_forces_and_partial_reset():
    env = SimpleNamespace(
        num_envs=3,
        device="cpu",
        step_dt=0.02,
        benchmark_spec={
            "push_distribution": {
                "start_range_s": [0.8, 0.8],
                "duration_s": 0.12,
                "force_range_n": [30.0, 60.0],
                "curriculum_steps": 0,
                "scenarios": [{"force_n": [30.0, 0.0, 0.0], "probability": 1.0}],
            }
        },
        common_step_counter=0,
    )
    sample_push_plan(env, torch.arange(3))
    before = env.push_plan["force_n"].clone()
    sample_push_plan(env, torch.tensor([1]))
    torch.testing.assert_close(env.push_plan["force_n"], before)
    assert torch.all(env.push_plan["force_n"][:, 0] == 30)


def test_discrete_distribution_rejects_fake_weights_and_hidden_curriculum():
    from evaluation.recovery import training_spec

    spec = training_spec([30, 120])
    spec["push_distribution"]["scenarios"] = [{"force_n": [30.0, 0.0, 0.0], "probability": 1.0}]
    with pytest.raises(ValueError, match="curriculum_steps"):
        validate_task(spec)
    spec["push_distribution"]["curriculum_steps"] = 0
    validate_task(spec)
    spec["push_distribution"]["scenarios"][0]["probability"] = 0.5
    with pytest.raises(ValueError, match="sum to one"):
        validate_task(spec)


def test_nonzero_feedback_comparison_does_not_reduce_to_pd():
    from scripts.adaptive_recovery import select_nonzero_feedback

    laws = [np.zeros((5, 29)), np.ones((5, 29))]
    rows = [[{"success": 1}], [{"success": 0}]]
    assert select_nonzero_feedback(laws, rows) == 1
    with pytest.raises(ValueError, match="nonzero"):
        select_nonzero_feedback(laws[:1], rows[:1])


def test_model_hypothesis_overlap_and_missing_coverage_cannot_identify_a_change():
    from algorithms.recovery_adaptation import compare_model_hypotheses

    def compare(a, b):
        return compare_model_hypotheses(
            {"nominal": {"status": a}, "delay": {"status": b}}, reference="nominal"
        )

    assert compare("compatible", "compatible")["supported_candidate"] is None
    assert compare("unknown", "compatible")["supported_candidate"] is None
    assert compare("model_mismatch", "model_mismatch")["supported_candidate"] is None
    result = compare("model_mismatch", "compatible")
    assert result["supported_candidate"] == "delay"
    assert result["candidate_change_evidence"]
    assert not result["causal_identification_claimed"]


def test_removed_gate_configuration_is_rejected_instead_of_ignored():
    spec = task_config("H3", "configs/tasks/h3_residual_rl.yaml")
    spec["residual"]["authority"] = {"quiet_tilt_rad": 0.04}
    with pytest.raises(ValueError, match="Unknown residual field"):
        validate_task(spec)
