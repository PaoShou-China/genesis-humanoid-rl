"""Improve local response consolidation with nonlinear calibration and held-out tests."""

import argparse
from copy import deepcopy
import json
import shutil
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import yaml

    from algorithms.response_orthogonal import select_pruning
    from evaluation.response import Assay
    from evaluation.recovery import case_bank, evaluate_bank
    from humanoid.provenance import archive_source, sha256, write_json, system_info

    def read(path):
        return json.loads(path.read_text())

    if not read(args.study / "status.json").get("completed"):
        raise ValueError("Complete the original response study first")
    actor_path = args.bundle / "policy.pt"
    if sha256(actor_path) != read(args.study / "manifest.json")["actor_sha256"]:
        raise ValueError("Refinement actor differs from the original study")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    archive_source(args.output)
    # Declared before new calibration; this bank is never used for fit/selection.
    test_bank = case_bank([60.0, 90.0], seed=17502, diagonal=True, repeats=2)
    write_json(args.output / "test_bank.json", test_bank)
    calibration_bank = read(args.study / "calibration_bank.json")
    original = read(args.study / "summary.json")
    initial = np.asarray(original["coefficients"]["response"])
    candidates = [
        {
            "name": f"response_{scale:g}",
            "coefficients": (initial * scale).tolist(),
            "relative_errors": [],
            "quality_passed": True,
        }
        for scale in (0.25, 0.5, 1.0)
    ]
    models = {
        "explicit_pd": {"mode": "explicit_pd", "delay_steps": [0, 0]},
        "delay_speed": {"mode": "explicit_pd", "delay_steps": [2, 2], "no_load_speed_rad_s": 20.0},
    }
    assays, traces, per_model = {}, {}, {}
    try:
        for name, model in models.items():
            print("nonlinear calibration", name, flush=True)
            assay = assays[name] = Assay(model, torch.jit.load(str(actor_path)).eval())
            base = assay.rollout(calibration_bank)
            teacher = assay.rollout(calibration_bank, teacher_scale=1.0)
            denominator = float(np.sum((teacher["response"] - base["response"]) ** 2))
            per_model[name] = {}
            for candidate in candidates:
                value = assay.rollout(calibration_bank, coeff=candidate["coefficients"])
                error = float(np.sum((value["response"] - teacher["response"]) ** 2))
                relative = error / denominator if denominator > 1e-12 else None
                candidate["relative_errors"].append(float("nan") if relative is None else relative)
                candidate["quality_passed"] &= (
                    value["max_tilt_rad"] <= 0.35 and value["max_displacement_m"] <= 0.25
                )
                per_model[name][candidate["name"]] = {
                    "relative_squared_error": relative,
                    "max_tilt_rad": value["max_tilt_rad"],
                    "max_displacement_m": value["max_displacement_m"],
                    "clipped_entries": value["clipped_entries"],
                }
                traces[f"{name}_{candidate['name']}"] = value["response"]
            traces[f"{name}_teacher"] = teacher["response"]
        decision = select_pruning(candidates, max_relative_error=0.1)
        selected = next((c for c in candidates if c["name"] == decision["selected"]), None)
        # Unknown responses are serialized as null; the selector never accepts them.
        serial_candidates = deepcopy(candidates)
        for candidate in serial_candidates:
            candidate["relative_errors"] = [
                v if np.isfinite(v) else None for v in candidate["relative_errors"]
            ]
        write_json(
            args.output / "selection.json",
            {
                "decision": decision,
                "candidates": serial_candidates,
                "per_model": per_model,
                "max_relative_squared_error": 0.1,
                "test_used": False,
            },
        )
        np.savez_compressed(args.output / "calibration_responses.npz", **traces)
        spec = deepcopy(assays["explicit_pd"].spec)
        names = assays["explicit_pd"].robot.joint_names
    except BaseException as error:
        if traces:
            np.savez_compressed(args.output / "partial_calibration.npz", **traces)
        write_json(args.output / "status.json", {"completed": False, "error": str(error)})
        raise
    finally:
        for assay in assays.values():
            assay.env.close()

    def matrix(coeff):
        # Shared features: [1, gravity_x, gravity_y, omega_x, omega_y].
        result = np.zeros((5, 29))
        ankle, hip = np.zeros(29), np.zeros(29)
        for side in ("left", "right"):
            ankle[names.index(f"{side}_ankle_pitch_joint")] = 2**-0.5
            hip[names.index(f"{side}_hip_pitch_joint")] = 2**-0.5
        result[0] = ankle * coeff[0] + hip * coeff[1]
        result[1] = ankle * coeff[2]
        result[4] = ankle * coeff[3]
        return result.tolist()

    laws = {
        "action": matrix(original["coefficients"]["action"]),
        "response": matrix(initial),
    }
    if selected:
        laws["guarded"] = matrix(selected["coefficients"])
    for name, law in laws.items():
        write_json(
            args.output / f"{name}_controller.json", {"name": name, "spec": spec, "linear_rad": law}
        )
    config = args.output / "task.yaml"
    config.write_text(yaml.safe_dump(spec, sort_keys=False))
    frozen = {
        "selection.json": sha256(args.output / "selection.json"),
        "test_bank.json": sha256(args.output / "test_bank.json"),
        "task.yaml": sha256(config),
        **{
            f"{name}_controller.json": sha256(args.output / f"{name}_controller.json")
            for name in laws
        },
    }
    actor_hash = sha256(actor_path)
    write_json(args.output / "freeze.json", frozen)
    try:
        results = {"Genesis": {}, "MuJoCo": {}}
        for name in ("pd", "teacher", *laws):
            print("held-out Genesis", name, flush=True)
            kwargs = (
                {"disable_residual": True}
                if name == "pd"
                else (
                    {"actor_path": actor_path} if name == "teacher" else {"linear_rad": laws[name]}
                )
            )
            value, _ = evaluate_bank(
                spec, test_bank, output=args.output / f"genesis_{name}", **kwargs
            )
            results["Genesis"][name] = value
            print("held-out MuJoCo", name, flush=True)
            argv = (
                ["--bundle", str(args.bundle)]
                if name == "teacher"
                else ["--task-config", str(config)]
            )
            if name == "pd":
                argv += ["--disable-residual"]
            elif name != "teacher":
                argv += ["--study-baseline", str(args.output / f"{name}_controller.json")]
            with (args.output / f"mujoco_{name}.log").open("w") as log:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "humanoid",
                        "sim2sim",
                        *argv,
                        "--case-bank",
                        str(args.output / "test_bank.json"),
                        "--output",
                        str(args.output / f"mujoco_{name}"),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if result.returncode:
                raise RuntimeError(f"MuJoCo {name} failed; original log preserved")
            results["MuJoCo"][name] = read(args.output / f"mujoco_{name}/summary.json")
        if not selected:
            for engine in results:
                results[engine]["guarded"] = {
                    **results[engine]["teacher"],
                    "alias": "teacher",
                    "reason": "Neural branch retained by calibration gate",
                }
        assert all(sha256(args.output / name) == digest for name, digest in frozen.items())
        assert sha256(actor_path) == actor_hash
        summary = {
            "calibration_decision": decision,
            "results": results,
            "training_seeds": [0],
            "new_policy_trained": False,
            "test_shift": "New initial states; 60/90N vs calibration 30N; diagonal directions",
            "MuJoCo_used_for_fit": False,
            "frozen_hashes_verified": True,
            "limitations": [
                "Single existing actor; no learning-efficiency claim",
                "Finite short recovery bank; no safety guarantee",
                "Both engine and disturbance shifts affect held-out MuJoCo",
                "Fallback preserves teacher behavior but does not establish a compression benefit",
            ],
        }
        selected_dir = args.output / "selected_controller"
        if selected:
            selected_dir.mkdir()
            shutil.copy2(config, selected_dir / "task.yaml")
            shutil.copy2(args.output / "guarded_controller.json", selected_dir / "controller.json")
        else:
            shutil.copytree(args.bundle, selected_dir)
        write_json(
            selected_dir / "consolidation.json",
            {
                "decision": decision,
                "teacher_policy_sha256": actor_hash,
                "frozen_selection_sha256": frozen["selection.json"],
                "format": "linear_descriptor" if selected else "unchanged_teacher_bundle",
            },
        )
        write_json(args.output / "summary.json", summary)
        write_json(
            args.output / "manifest.json",
            {
                "system": system_info(),
                "actor_sha256": actor_hash,
                "original_study_summary_sha256": sha256(args.study / "summary.json"),
            },
        )
        write_json(args.output / "status.json", {"completed": True})
        print(json.dumps(summary, indent=2))
    except BaseException as error:
        write_json(args.output / "status.json", {"completed": False, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
