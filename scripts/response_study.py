"""Probe response-space controller decomposition in real Genesis dynamics.

This is an offline, local decomposition assay of an existing residual actor.
It neither trains a new PPO algorithm nor validates hardware transfer.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from algorithms.response_orthogonal import project_response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--basis-step", type=float, default=0.002)
    parser.add_argument("--teacher-step", type=float, default=0.1)
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in (args.basis_step, args.teacher_step)):
        parser.error("Finite-difference steps must be positive")
    import torch

    from evaluation.recovery import case_bank, validate_bank
    from evaluation.response import Assay
    from humanoid.provenance import archive_source, sha256, system_info, write_json

    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    archive_source(args.output)
    actor_hash = sha256(args.actor)
    actor = torch.jit.load(str(args.actor), map_location="cpu").eval()
    banks = {}
    for name, seed in (("calibration", 17400), ("validation", 17401)):
        bank = case_bank([30.0], seed=seed, diagonal=name == "validation")
        bank["horizon_s"] = 2.0
        banks[name] = validate_bank(bank)
        write_json(args.output / f"{name}_bank.json", bank)

    models = {
        "explicit_pd": {"mode": "explicit_pd", "delay_steps": [0, 0]},
        "delay_speed": {"mode": "explicit_pd", "delay_steps": [2, 2], "no_load_speed_rad_s": 20.0},
    }
    assays, derivatives, directions, action_matrices, action_targets = {}, [], [], [], []
    artifacts = {}
    try:
        for name, model in models.items():
            print("calibrate", name, flush=True)
            assay = assays[name] = Assay(model, actor)
            bank = banks["calibration"]
            base = assay.rollout(bank)
            repeat = assay.rollout(bank)
            error = float(np.max(np.abs(base["response"] - repeat["response"])))
            if error > 1e-6:
                raise RuntimeError(f"Cold-reset repeatability failed: {error}")
            target_plus = assay.rollout(bank, teacher_scale=args.teacher_step)
            target_minus = assay.rollout(bank, teacher_scale=-args.teacher_step)
            direction = (target_plus["response"] - target_minus["response"]) / (
                2 * args.teacher_step
            )
            columns = []
            for i in range(4):
                delta = np.eye(4)[i] * args.basis_step
                plus, minus = assay.rollout(bank, coeff=delta), assay.rollout(bank, coeff=-delta)
                columns.append((plus["response"] - minus["response"]) / (2 * args.basis_step))
            derivatives.append(np.stack(columns, -1).reshape(-1, 4))
            directions.append(direction.ravel())
            action_matrices.append(base["basis"].reshape(-1, 4))
            action_targets.append(base["actions"].ravel())
            artifacts[f"{name}_D"] = derivatives[-1]
            artifacts[f"{name}_v"] = directions[-1]
            artifacts[f"{name}_base_response"] = base["response"]
            artifacts[f"{name}_action_basis"] = action_matrices[-1]
            artifacts[f"{name}_teacher_on_base"] = action_targets[-1]
            write_json(
                args.output / f"{name}_calibration.json",
                {"reset_response_error": error, "spec": deepcopy(assay.spec)},
            )
        matrix, target = np.concatenate(derivatives), np.concatenate(directions)
        response_fit = project_response(matrix, target, rtol=1e-6)
        action_fit = project_response(
            np.concatenate(action_matrices), np.concatenate(action_targets), rtol=1e-6
        )
        coefficients = {"action": action_fit.coefficients, "response": response_fit.coefficients}
        write_json(
            args.output / "frozen_coefficients.json",
            {k: v.tolist() for k, v in coefficients.items()},
        )
        frozen_hash = sha256(args.output / "frozen_coefficients.json")
        results = {}
        for name, assay in assays.items():
            print("validate", name, flush=True)
            bank = banks["validation"]
            base, teacher = assay.rollout(bank), assay.rollout(bank, teacher_scale=1.0)
            results[name] = {}
            for method, coeff in coefficients.items():
                candidate = assay.rollout(bank, coeff=coeff)
                error = candidate["response"] - teacher["response"]
                teacher_change = teacher["response"] - base["response"]
                denominator = float(np.sum(teacher_change**2))
                results[name][method] = {
                    "response_rmse": float(np.sqrt(np.mean(error**2))),
                    "relative_squared_error": float(np.sum(error**2) / denominator)
                    if denominator > 1e-12
                    else None,
                    "max_tilt_rad": candidate["max_tilt_rad"],
                    "max_displacement_m": candidate["max_displacement_m"],
                    "clipped_entries": candidate["clipped_entries"],
                }
                artifacts[f"{name}_validation_{method}"] = candidate["response"]
            rebuilt = assay.rollout(bank, coeff=response_fit.coefficients, reconstruct=True)
            results[name]["reconstruction_max_response_error"] = float(
                np.max(np.abs(rebuilt["response"] - teacher["response"]))
            )
            artifacts[f"{name}_validation_teacher"] = teacher["response"]
            artifacts[f"{name}_validation_base"] = base["response"]
        assert sha256(args.output / "frozen_coefficients.json") == frozen_hash
        assert sha256(args.actor) == actor_hash
        summary = {
            "study": "Local response-orthogonal decomposition assay",
            "rank": response_fit.rank,
            "singular_values": response_fit.singular_values.tolist(),
            "calibration_unexplained_response_fraction": response_fit.unexplained_fraction,
            "normal_equation_error": response_fit.normal_equation_error,
            "coefficients": {k: v.tolist() for k, v in coefficients.items()},
            "validation": results,
            "limitations": [
                "Existing actor analyzed; no new PPO policy trained",
                "Two actuator configurations within Genesis, not two engines",
                "Low-force 2-second local assay, not recovery success evaluation",
                "Contact/saturation invalidate global differentiability claims",
                "Fixed 4-feature controller family; no universal necessity claim",
            ],
        }
        np.savez_compressed(args.output / "responses.npz", **artifacts)
        write_json(args.output / "summary.json", summary)
        write_json(
            args.output / "manifest.json",
            {
                "actor_sha256": actor_hash,
                "system": system_info(),
                "basis_step": args.basis_step,
                "teacher_step": args.teacher_step,
                "frozen_coefficients_sha256": frozen_hash,
            },
        )
        write_json(args.output / "status.json", {"completed": True, "new_policy_trained": False})
        print(json.dumps(summary, indent=2))
    except BaseException as error:
        if artifacts:
            np.savez_compressed(args.output / "partial_responses.npz", **artifacts)
        write_json(args.output / "status.json", {"completed": False, "error": str(error)})
        raise
    finally:
        for assay in assays.values():
            assay.env.close()


if __name__ == "__main__":
    main()
