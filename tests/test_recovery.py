"""Reproducible cases, physical pulse timing and conservative boundary summaries."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evaluation.recovery import case_bank, summarize, training_spec
from evaluation.protocol import fingerprint
from humanoid.config import validate_task
from humanoid.disturbances import sample_push_plan


def test_frozen_bank_is_independent_of_other_rng_and_has_exact_initial_states():
    bank = case_bank([30.0, 60.0], seed=17000)
    np.random.seed(5)
    np.random.random(100)
    assert fingerprint(bank) == fingerprint(case_bank([30.0, 60.0], seed=17000))
    assert fingerprint(bank) != fingerprint(case_bank([30.0, 60.0], seed=17001))
    assert all(len(case["q"]) == 29 and len(case["root_state"]) == 13 for case in bank["cases"])
    for case in bank["cases"]:
        assert case["start_s"] / 0.02 == pytest.approx(round(case["start_s"] / 0.02))


def test_training_distribution_resets_only_requested_slots():
    spec = training_spec([30.0, 120.0])
    validate_task(spec)
    env = SimpleNamespace(
        benchmark_spec=spec, num_envs=3, device="cpu", step_dt=0.02, common_step_counter=400
    )
    sample_push_plan(env, torch.arange(3))
    saved = {key: value[1:].clone() for key, value in env.push_plan.items()}
    sample_push_plan(env, torch.tensor([0]))
    for key, value in saved.items():
        torch.testing.assert_close(value, env.push_plan[key][1:])
    magnitude = env.push_plan["force_n"].norm(dim=-1)
    assert ((magnitude >= 30) & (magnitude <= 120)).all()


def test_boundary_never_skips_a_failed_lower_force():
    rows = []
    for force, success in [(0.0, 1), (30.0, 1), (60.0, 0), (120.0, 1)]:
        rows.append(
            {
                "force_n": force,
                "success": success,
                "recovery_s": 0.5,
                "energy_j": 1.0,
                "push_exposed": force > 0,
            }
        )
    assert summarize(rows)["all_direction_force_limit_n"] == 30.0


def test_distribution_requires_room_for_recovery():
    spec = training_spec([30.0, 120.0])
    spec["push_distribution"]["start_range_s"] = [3.5, 3.8]
    with pytest.raises(ValueError, match="recovery window"):
        validate_task(spec)


def test_bank_rejects_inconsistent_force_before_simulation():
    from evaluation.recovery import validate_bank

    bank = case_bank([30.0], seed=1)
    validate_bank(bank)
    bank["cases"][-1]["force_magnitude_n"] = 50.0
    with pytest.raises(ValueError, match="disagree"):
        validate_bank(bank)


def test_bank_rejects_bad_quaternion():
    from evaluation.recovery import validate_bank

    bank = case_bank([30.0], seed=1)
    bank["cases"][0]["root_state"][3] = 0.0
    with pytest.raises(ValueError, match="quaternion"):
        validate_bank(bank)


def test_resume_rejects_a_different_training_budget(tmp_path, monkeypatch):
    import json
    import sys
    from scripts.recovery_study import main

    (tmp_path / "design.json").write_text(
        json.dumps({"seeds": [0, 1, 2], "iterations": 300, "transitions_per_run": 19200})
    )
    monkeypatch.setattr(
        sys, "argv", ["recovery_study", "--output", str(tmp_path), "--iterations", "301"]
    )
    with pytest.raises(ValueError, match="another seed/budget"):
        main()
