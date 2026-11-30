"""Run development-only recovery diagnosis, interventions and frozen evaluation.

A bounded feedback library supplies positive recovery witnesses, not an oracle
or an impossibility certificate. The model update is measured on prediction
error only; it is not automatically credited with closed-loop improvement.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from algorithms.recovery_adaptation import (
    HistoryPredictor,
    compare_model_hypotheses,
    diagnose,
    evidence_tilt,
    history_features,
    select_intervention,
)
from evaluation.protocol import fingerprint
from evaluation.recovery import case_bank, evaluate_bank, training_spec
from humanoid.config import ROOT, validate_task
from humanoid.provenance import write_json


def read(path):
    return json.loads(path.read_text())


def feedback_library(count, seed=18000):
    """Small symmetric ankle/hip feedback search; explicitly not MPPI."""
    import yaml

    names = [
        j["name"]
        for j in yaml.safe_load((ROOT / "configs/robots/g1_29dof.yaml").read_text())["joints"]
    ]
    rng = np.random.default_rng(seed)
    laws = [np.zeros((5, 29))]
    for _ in range(count):
        law = np.zeros((5, 29))
        for axis, joint in ((0, "pitch"), (1, "roll")):
            # Include both signs: contact and kinematic coupling are not assumed.
            for group in ("ankle", "hip"):
                gain, damping = rng.uniform(-0.3, 0.3), rng.uniform(-0.04, 0.04)
                for side in ("left", "right"):
                    idx = names.index(f"{side}_{group}_{joint}_joint")
                    law[axis + 1, idx] = gain
                    law[axis + 3, idx] = damping
        laws.append(law)
    return [law.tolist() for law in laws]


def fit_history(records, calibration):
    """Episode boundaries are preserved before pooling causal windows."""

    def arrays(episodes):
        x, y, actions = [], [], []
        for episode in episodes:
            if len(episode["actions"]) < 2:
                continue
            xx, yy = history_features(episode["states"], episode["actions"], episode["context"])
            x.append(xx)
            y.append(yy)
            actions.extend(episode["actions"])
        if not x:
            raise ValueError("No nonterminal episode histories for prediction")
        return np.concatenate(x), np.concatenate(y), np.asarray(actions)

    x, y, a = arrays(records)
    cx, cy, _ = arrays(calibration)
    return HistoryPredictor.fit(x, y, cx, cy, a)


def select_nonzero_feedback(laws, rows):
    """Select a nonzero feedback candidate separately from the zero-PD reference."""
    eligible = [i for i, law in enumerate(laws) if np.any(np.asarray(law) != 0)]
    if not eligible or len(laws) != len(rows):
        raise ValueError("A nonzero feedback candidate and paired results are required")
    return max(eligible, key=lambda i: sum(r["success"] for r in rows[i]))


def assess_episodes(model, episodes):
    result = []
    for episode in episodes:
        if len(episode["actions"]) < 2:
            result.append(
                {"case_id": episode["case_id"], "status": "unknown", "reason": "short_history"}
            )
            continue
        x, y = history_features(episode["states"], episode["actions"], episode["context"])
        result.append({"case_id": episode["case_id"], **model.assess(x, y)})
    return result


def paired_prediction_loss(before, after, episodes):
    """Evaluate both predictors using one fixed normalization, episode paired."""
    result = []
    for episode in episodes:
        if len(episode["actions"]) < 2:
            continue
        x, y = history_features(episode["states"], episode["actions"], episode["context"])
        errors = {}
        for name, model in (("before", before), ("after", after)):
            z = (x - model.mean) / model.scale
            prediction = np.column_stack([np.ones(len(z)), z]) @ model.weights
            errors[name] = float(np.mean(((prediction - y) / before.output_scale) ** 2))
        result.append({"case_id": episode["case_id"], **errors})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--seed", type=int, default=18000)
    parser.add_argument("--horizon", type=float, default=4.0)
    parser.add_argument(
        "--train-iterations",
        type=int,
        default=0,
        help="If positive, train equal-budget uniform and evidence-weighted PPO",
    )
    parser.add_argument("--train-envs", type=int, default=8)
    parser.add_argument("--actor", type=Path, help="Optional frozen residual actor under test")
    args = parser.parse_args()
    if (
        args.candidates < 1
        or args.train_iterations < 0
        or args.train_envs < 1
        or not np.isfinite(args.horizon)
        or args.horizon < 2
        or not np.isclose(args.horizon / 0.02, round(args.horizon / 0.02))
    ):
        parser.error("Positive search/env counts and nonnegative training iterations required")
    import torch
    import yaml

    torch.set_num_threads(4)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = training_spec([60.0, 120.0])
    spec["reward_profile"] = "minimal"
    spec["rewards"] = {"effort_cost": 0.0, "slew_cost": 0.0}
    dev = case_bank([60.0, 120.0], seed=args.seed)
    calibration = case_bank([60.0, 120.0], seed=args.seed + 1)
    heldout = case_bank([60.0, 120.0], seed=args.seed + 2, diagonal=True)
    for bank in (dev, calibration, heldout):
        bank["horizon_s"] = args.horizon
    spec["episode_length_s"] = args.horizon
    laws = feedback_library(args.candidates, args.seed)
    write_json(
        out / "design.json",
        {
            "seed": args.seed,
            "search_candidates": len(laws),
            "train_iterations": args.train_iterations,
            "horizon_s": args.horizon,
            "heldout_bank_hash": fingerprint(heldout),
            "search_is_bounded_library": True,
            "hardware_validated": False,
        },
    )
    for name, bank in (("development", dev), ("calibration", calibration), ("heldout", heldout)):
        write_json(out / f"{name}_bank.json", bank)
    costs = {}

    def bench(name, config, bank, **kwargs):
        print(f"EVALUATING {name}", flush=True)
        start = time.perf_counter()
        evaluate_bank(config, bank, output=out / name, **kwargs)
        costs[name] = {
            "wall_seconds": time.perf_counter() - start,
            "episodes": len(bank["cases"]),
            "policy_steps_upper_bound": len(bank["cases"]) * round(bank["horizon_s"] / 0.02),
            "simulated_control_transitions": read(out / name / "summary.json")[
                "simulated_control_transitions"
            ],
        }
        return read(out / name / "episodes.json")

    policy = bench("development_policy", spec, dev, actor_path=args.actor, record_history=True)
    all_rows, train_histories, calibration_histories = [], [], []
    for idx, law in enumerate(laws):
        rows = bench(f"search_{idx}", spec, dev, linear_rad=law, record_history=True)
        all_rows.append(rows)
        train_histories.extend(read(out / f"search_{idx}" / "history.json")["episodes"])
        bench(f"calibration_{idx}", spec, calibration, linear_rad=law, record_history=True)
        calibration_histories.extend(read(out / f"calibration_{idx}" / "history.json")["episodes"])
    # Freeze the best development controller before looking at heldout outcomes.
    best = select_nonzero_feedback(laws, all_rows)
    # Replay witnesses separately: equality is checked per case, not by mean score.
    confirmations = []
    for idx, law in enumerate(laws):
        confirmation = bench(f"witness_replay_{idx}", spec, dev, linear_rad=law)
        confirmations.append(
            [
                int(a["success"] and b["success"])
                for a, b in zip(all_rows[idx], confirmation, strict=True)
            ]
        )
    witness = np.max(confirmations, axis=0).astype(int)
    model = fit_history(train_histories, calibration_histories)
    model_path = out / "history_model.npz"
    np.savez(model_path, **vars(model))
    prediction = assess_episodes(
        model, read(out / "development_policy" / "history.json")["episodes"]
    )
    # Expanded authority changes the residual cap only; motor limits stay fixed.
    expanded = deepcopy(spec)
    expanded["residual"]["max_position_rad"] = 0.1
    expanded_rows = bench("expanded_authority_trial", expanded, dev, linear_rad=laws[best])
    expanded_replay = bench("expanded_authority_replay", expanded, dev, linear_rad=laws[best])
    expanded_witness = [
        a["success"] and b["success"] for a, b in zip(expanded_rows, expanded_replay, strict=True)
    ]
    diagnoses = [
        {
            "case_id": row["case_id"],
            "prediction": pred,
            **diagnose(
                policy_success=bool(row["success"]),
                model_status=pred["status"],
                same_budget_witness=bool(witness[i]),
                expanded_budget_witness=bool(expanded_witness[i]),
            ),
        }
        for i, (row, pred) in enumerate(zip(policy, prediction, strict=True))
    ]
    weights = evidence_tilt(np.ones(len(policy)), [r["success"] for r in policy], witness)
    uniform_spec, weighted_spec = deepcopy(spec), deepcopy(spec)
    scenarios = [
        {"force_n": case["force_n"], "probability": 1 / len(dev["cases"])} for case in dev["cases"]
    ]
    for config in (uniform_spec, weighted_spec):
        config["push_distribution"]["curriculum_steps"] = 0
        config["push_distribution"]["scenarios"] = deepcopy(scenarios)
    for row, weight in zip(weighted_spec["push_distribution"]["scenarios"], weights, strict=True):
        row["probability"] = float(weight)
    for name, config in (("uniform", uniform_spec), ("evidence", weighted_spec)):
        validate_task(config)
        (out / f"{name}_training.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    # A model refresh is evaluated separately on prediction; no fabricated
    # controller gain is attributed to a predictor that does not drive actions.
    changed = deepcopy(spec)
    changed["actuator"]["delay_steps"] = [2, 2]
    changed_histories = []
    for idx, law in enumerate(laws):
        bench(f"changed_fit_{idx}", changed, dev, linear_rad=law, record_history=True)
        changed_histories.extend(read(out / f"changed_fit_{idx}" / "history.json")["episodes"])
    bench("changed_calibration", changed, calibration, linear_rad=laws[best], record_history=True)
    changed_cal = read(out / "changed_calibration" / "history.json")["episodes"]
    updated = fit_history(changed_histories, changed_cal)
    # Independent history check bank, distinct from final controller test bank.
    model_check = case_bank([60.0, 120.0], seed=args.seed + 3)
    model_check["horizon_s"] = args.horizon
    bench("changed_model_check", changed, model_check, linear_rad=laws[best], record_history=True)
    check_hist = read(out / "changed_model_check" / "history.json")["episodes"]
    prediction_comparison = {
        "before": assess_episodes(model, check_hist),
        "after": assess_episodes(updated, check_hist),
        "paired_normalized_mse": paired_prediction_loss(model, updated, check_hist),
        "closed_loop_gain_claimed": False,
    }
    prediction_comparison["model_hypotheses"] = [
        {
            "case_id": before["case_id"],
            **compare_model_hypotheses(
                {"nominal_delay": before, "changed_delay": after}, reference="nominal_delay"
            ),
        }
        for before, after in zip(
            prediction_comparison["before"], prediction_comparison["after"], strict=True
        )
    ]
    # Describe the trial; the correlated development bank cannot authorize deployment.
    decisions = select_intervention(
        [r["success"] for r in policy],
        {
            "fixed_feedback_trial": {
                "success": [r["success"] for r in all_rows[best]],
                "extra_cost": sum(costs[f"search_{i}"]["wall_seconds"] for i in range(len(laws)))
                / len(policy),
            }
        },
    )
    decisions["bounds_applicable"] = False
    decisions["caution"] = "Small structured case bank is correlated; bounds are descriptive only"
    # Never deploy an intervention automatically on this correlated development bank.
    decisions["automatic_deployment"] = False
    trained = {}
    if args.train_iterations:
        ppo = yaml.safe_load((ROOT / "configs/algorithms/ppo_residual.yaml").read_text())
        ppo["max_iterations"] = args.train_iterations
        (out / "ppo.yaml").write_text(yaml.safe_dump(ppo))
        for name in ("uniform", "evidence"):
            start = time.perf_counter()
            command = [
                sys.executable,
                "-m",
                "humanoid",
                "train",
                "--task",
                "H3",
                "--task-config",
                str(out / f"{name}_training.yaml"),
                "--ppo-config",
                str(out / "ppo.yaml"),
                "--num-envs",
                str(args.train_envs),
                "--seed",
                str(args.seed),
                "--device",
                "cpu",
                "--output",
                str(out / name),
            ]
            with (out / f"{name}_train.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "humanoid",
                    "export",
                    "--checkpoint",
                    str(out / name / "model_final.pt"),
                    "--output",
                    str(out / f"{name}_export"),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            costs[f"train_{name}"] = {
                "wall_seconds": time.perf_counter() - start,
                "transitions": args.train_iterations * ppo["num_steps_per_env"] * args.train_envs,
            }
            trained[name] = out / f"{name}_export" / "policy.pt"
        training_trials = {}
        for name, actor in trained.items():
            training_trials[name] = bench(
                f"development_{name}_trained", spec, dev, actor_path=actor
            )
        # A common initial actor is necessary to attribute further training gains.
        # Fresh zero-initialized runs are sampler comparisons, not continuation.
        decisions["training_comparison"] = {
            "uniform": [r["success"] for r in training_trials["uniform"]],
            "evidence": [r["success"] for r in training_trials["evidence"]],
            "training_transitions_equal": True,
            "continuation_gain_claimed": False,
        }
    write_json(
        out / "freeze.json",
        {
            "best_law_index": best,
            "laws": laws,
            "weights": weights.tolist(),
            "selection_uses_heldout": False,
        },
    )
    # Outcomes are collected only after samplers, policies and controllers freeze.
    for name, actor in trained.items():
        bench(f"heldout_{name}", spec, heldout, actor_path=actor)
    for name, config, kwargs in (
        ("heldout_policy", spec, {"actor_path": args.actor}),
        ("heldout_feedback", spec, {"linear_rad": laws[best]}),
    ):
        bench(name, config, heldout, **kwargs)
    summary = {
        "diagnoses": diagnoses,
        "prediction_comparison": prediction_comparison,
        "intervention_decision": decisions,
        "costs": costs,
        "weights": weights.tolist(),
        "witnesses": witness.tolist(),
        "best_feedback_index": best,
        "uniform_and_evidence_equal": bool(np.allclose(weights, 1 / len(weights))),
        "heldout": {
            name: read(out / name / "summary.json")
            for name in ("heldout_policy", "heldout_feedback")
        },
        "convergence_claimed": False,
        "formal_stability_claimed": False,
        "identifiability_theorem_claimed": False,
    }
    write_json(out / "summary.json", summary)
    write_json(out / "status.json", {"completed": True})
    print(
        json.dumps(
            {
                "output": str(out),
                "best_feedback": best,
                "sampler_changed": not summary["uniform_and_evidence_equal"],
                "decision": decisions["selected"],
            }
        )
    )


if __name__ == "__main__":
    main()
