"""Execute the five ordered H3 development stages with frozen case banks."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=["all", "boundary", "train", "models", "ablation", "mechanism", "transfer"],
        default="all",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument(
        "--device", default="cpu", help="Training device; frozen evaluation currently runs on CPU"
    )
    parser.add_argument("--train-envs", type=int, default=8)
    args = parser.parse_args()
    if args.iterations < 1 or args.train_envs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Positive training budget and unique seeds required")
    import numpy as np
    import torch
    import yaml
    from evaluation.recovery import case_bank, training_spec, evaluate_bank
    from humanoid.provenance import write_json, sha256
    from humanoid.config import ROOT

    torch.set_num_threads(4)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ppo_defaults = yaml.safe_load((ROOT / "configs/algorithms/ppo_residual.yaml").read_text())
    transitions = args.iterations * ppo_defaults["num_steps_per_env"] * args.train_envs

    def read(path):
        return json.loads(path.read_text())

    if (out / "design.json").exists():
        design = read(out / "design.json")
        expected = {
            "seeds": args.seeds,
            "iterations": args.iterations,
            "transitions_per_run": transitions,
        }
        if any(design.get(key) != value for key, value in expected.items()):
            raise ValueError("Existing study has another seed/budget design; use a new output")
        if design.get("training_device", args.device) != args.device:
            raise ValueError("Existing study has another training device; use a new output")

    def yaml_file(path, value):
        if path.exists() and yaml.safe_load(path.read_text()) != value:
            raise ValueError(f"Refusing to change a frozen configuration: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
        return path

    def command(name, argv):
        print(name, flush=True)
        with (out / f"{name}.log").open("a") as log:
            result = subprocess.run(
                [sys.executable, "-u", "-m", "humanoid", *argv],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise RuntimeError(f"{name} failed; original log preserved")

    def bench(name, spec, bank, **kwargs):
        target = out / name
        if (target / "status.json").exists() and read(target / "status.json").get("completed"):
            from evaluation.protocol import fingerprint

            manifest = read(target / "manifest.json")
            expected = deepcopy(spec)
            expected.pop("push_distribution", None)
            expected["episode_length_s"] = bank["horizon_s"]
            expected["push"] = {"start_s": 0.8, "duration_s": 0.12, "force_n": [0.0, 0.0, 0.0]}
            if kwargs.get("disable_residual"):
                expected["residual"]["enabled"] = False
            if manifest["spec"] != expected:
                raise ValueError("Cached recovery run has a different task/controller config")
            for field in ("constant_rad", "linear_rad", "gain_schedule"):
                if manifest.get(field) != kwargs.get(field):
                    raise ValueError("Cached recovery run uses another controller law")
            if manifest["bank_sha256"] != fingerprint(bank):
                raise ValueError("Cached recovery run belongs to a different bank")
            if kwargs.get("actor_path") and manifest.get("actor_sha256") != sha256(
                kwargs["actor_path"]
            ):
                raise ValueError("Cached recovery run belongs to a different actor")
            return read(target / "summary.json"), read(target / "residual_diagnostics.json")
        print(name, flush=True)
        return evaluate_bank(spec, bank, output=target, **kwargs)

    def fit_train(variant, seed):
        spec = read(out / "training_spec.json")
        spec["rewards"] = (
            {"effort_cost": 0.0, "slew_cost": 0.0}
            if variant == "target"
            else ({"slew_cost": 0.0} if variant == "effort" else {})
        )
        config = yaml_file(out / "configs" / f"{variant}.yaml", spec)
        ppo = deepcopy(ppo_defaults)
        ppo.update(max_iterations=args.iterations, save_interval=max(1, args.iterations // 3))
        ppo_path = yaml_file(out / "configs" / "ppo.yaml", ppo)
        run = out / f"train_{variant}_seed{seed}"
        if not (run / "status.json").exists() or not read(run / "status.json").get(
            "training_completed"
        ):
            command(
                f"train_{variant}_seed{seed}",
                [
                    "train",
                    "--task",
                    "H3",
                    "--task-config",
                    str(config),
                    "--ppo-config",
                    str(ppo_path),
                    "--num-envs",
                    str(args.train_envs),
                    "--seed",
                    str(seed),
                    "--device",
                    args.device,
                    "--output",
                    str(run),
                ],
            )
        bundle = out / f"export_{variant}_seed{seed}"
        if not (bundle / "policy.pt").exists():
            command(
                f"export_{variant}_seed{seed}",
                ["export", "--checkpoint", str(run / "model_final.pt"), "--output", str(bundle)],
            )
        return spec, bundle

    def boundary():
        spec = training_spec([30.0, 240.0])
        bank = case_bank([30.0, 60.0, 120.0, 240.0], seed=17000)
        write_json(out / "calibration_bank.json", bank)
        result, _ = bench("01_pd_boundary", spec, bank, disable_residual=True)
        if result["quiet_success_rate"] != 1.0:
            raise RuntimeError(
                "Base PD failed quiet cases; repair baseline before residual training"
            )
        levels = [30.0, 60.0, 120.0, 240.0]
        failing = next(
            (f for f in levels if result["by_force"][str(f)]["success_rate"] < 1.0), None
        )
        if failing is None:
            raise RuntimeError(
                "No PD boundary found; expand calibration force grid before training"
            )
        previous = max([f for f in levels if f < failing], default=15.0)
        spec = training_spec([previous * 0.5, failing])
        write_json(out / "training_spec.json", spec)
        force_grid = [previous, (previous + failing) / 2]
        validation = case_bank(force_grid, seed=17100, repeats=2)
        test = case_bank(force_grid, seed=17200, repeats=2, diagonal=True)
        write_json(out / "validation_bank.json", validation)
        write_json(out / "test_bank.json", test)
        write_json(
            out / "design.json",
            {
                "seeds": args.seeds,
                "iterations": args.iterations,
                "transitions_per_run": transitions,
                "training_device": args.device,
                "training_envs": args.train_envs,
                "training_force_range_n": spec["push_distribution"]["force_range_n"],
                "selection": "Validation success, then quiet success, then fewer costs; test read only after freeze",
                "motion": "Initial q/dq/root and force pulses are replayed, not just seed matched",
                "hardware_validated": False,
            },
        )

    def train():
        bank = read(out / "validation_bank.json")
        spec = read(out / "training_spec.json")
        bench("02_validation_base", spec, bank, disable_residual=True)
        for seed in args.seeds:
            trained, bundle = fit_train("full", seed)
            bench(f"02_validation_full_seed{seed}", trained, bank, actor_path=bundle / "policy.pt")

    def models():
        bank = read(out / "validation_bank.json")
        spec = read(out / "training_spec.json")
        bundle = out / f"export_full_seed{args.seeds[0]}"
        for name, actuator in (
            ("implicit", {"mode": "implicit"}),
            (
                "delay_limit",
                {"mode": "explicit_pd", "delay_steps": [2, 2], "no_load_speed_rad_s": 20.0},
            ),
            (
                "bam",
                {
                    "mode": "bam",
                    "parameter_file": "configs/actuators/bam_illustrative.yaml",
                    "allow_unidentified": True,
                    "delay_steps": [0, 0],
                },
            ),
        ):
            model = deepcopy(spec)
            model["actuator"] = actuator
            bench(f"03_model_{name}_base", model, bank, disable_residual=True)
            bench(f"03_model_{name}_residual", model, bank, actor_path=bundle / "policy.pt")

    def ablation():
        bank = read(out / "validation_bank.json")
        for variant in ("target", "effort"):
            for seed in args.seeds:
                spec, bundle = fit_train(variant, seed)
                bench(
                    f"04_validation_{variant}_seed{seed}",
                    spec,
                    bank,
                    actor_path=bundle / "policy.pt",
                )
        scores = []
        for variant, complexity in (("target", 0), ("effort", 1), ("full", 2)):
            prefix = "02" if variant == "full" else "04"
            values = [
                read(out / f"{prefix}_validation_{variant}_seed{s}" / "summary.json")
                for s in args.seeds
            ]
            scores.append(
                {
                    "variant": variant,
                    "mean_success_rate": float(np.mean([v["success_rate"] for v in values])),
                    "quiet_success_rate": float(np.mean([v["quiet_success_rate"] for v in values])),
                    "n_costs": complexity,
                }
            )
        selected = max(
            scores, key=lambda x: (x["mean_success_rate"], x["quiet_success_rate"], -x["n_costs"])
        )
        write_json(
            out / "reward_selection.json",
            {"scores": scores, "selected": selected, "test_used": False},
        )

    def mechanism():
        chosen = read(out / "reward_selection.json")["selected"]["variant"]
        prefix = "02" if chosen == "full" else "04"
        diagnosis = read(
            out / f"{prefix}_validation_{chosen}_seed{args.seeds[0]}" / "residual_diagnostics.json"
        )
        spec = read(out / "training_spec.json")
        bank = read(out / "validation_bank.json")
        candidates = []
        for gain in (8.0, 16.0, 32.0):
            candidate = deepcopy(spec)
            candidate["pd_gains"] = {"stiffness_scale": gain, "damping_scale": gain**0.5}
            summary, _ = bench(f"05_static_gain{int(gain)}", candidate, bank, disable_residual=True)
            candidates.append(
                {"name": f"static_gain{int(gain)}", "spec": candidate, "summary": summary}
            )
        for boost, threshold in ((1.25, 0.1), (1.5, 0.2)):
            law = {"boost": boost, "threshold_rad": threshold}
            summary, _ = bench(
                f"05_gain_schedule_{boost}", spec, bank, disable_residual=True, gain_schedule=law
            )
            candidates.append(
                {
                    "name": f"gain_schedule_{boost}",
                    "spec": spec,
                    "summary": summary,
                    "gain_schedule": law,
                }
            )
        for name, parameter in (
            ("constant", "mean_residual_rad"),
            ("linear", "linear_coefficients_rad"),
        ):
            kwargs = {"constant_rad" if name == "constant" else "linear_rad": diagnosis[parameter]}
            summary, _ = bench(f"05_{name}", spec, bank, **kwargs)
            candidates.append({"name": name, "spec": spec, "summary": summary, **kwargs})
        best = max(
            candidates,
            key=lambda x: (
                x["summary"]["success_rate"],
                x["summary"]["quiet_success_rate"],
                -x["summary"]["mean_energy_j"],
            ),
        )
        write_json(
            out / "baseline_selection.json",
            {
                "candidates": candidates,
                "selected": best,
                "diagnostics": diagnosis,
                "test_used": False,
                "note": "Constant/linear fits use the first seed validation policy outputs; they test compressibility, not independent classical optimality",
            },
        )

    def transfer():
        bank = read(out / "test_bank.json")
        chosen = read(out / "reward_selection.json")["selected"]["variant"]
        baseline = read(out / "baseline_selection.json")["selected"]
        frozen = {
            str(path.relative_to(out)): sha256(path)
            for path in sorted(out.glob(f"export_{chosen}_seed*/policy.pt"))
        }
        frozen.update(
            {
                name: sha256(out / name)
                for name in ("test_bank.json", "reward_selection.json", "baseline_selection.json")
            }
        )
        if (out / "freeze.json").exists() and read(out / "freeze.json") != frozen:
            raise ValueError("Frozen policies or selections changed; refusing to re-seal")
        write_json(out / "freeze.json", frozen)
        kwargs = {
            k: baseline[k] for k in ("constant_rad", "linear_rad", "gain_schedule") if k in baseline
        }
        bench(
            "06_test_selected_base",
            baseline["spec"],
            bank,
            disable_residual=not bool(kwargs.get("constant_rad") or kwargs.get("linear_rad")),
            **kwargs,
        )
        spec = read(out / "training_spec.json")
        bench("06_test_original_base", spec, bank, disable_residual=True)
        for seed in args.seeds:
            trained = read(out / f"train_{chosen}_seed{seed}" / "task.json")
            bundle = out / f"export_{chosen}_seed{seed}"
            bench(f"06_test_residual_seed{seed}", trained, bank, actor_path=bundle / "policy.pt")
            target = out / f"06_mujoco_seed{seed}"
            if not (target / "status.json").exists() or not read(target / "status.json").get(
                "evaluation_completed"
            ):
                command(
                    f"06_mujoco_seed{seed}",
                    [
                        "sim2sim",
                        "--bundle",
                        str(bundle),
                        "--case-bank",
                        str(out / "test_bank.json"),
                        "--output",
                        str(target),
                    ],
                )
        base_path = yaml_file(out / "configs" / "selected_base.yaml", baseline["spec"])
        target = out / "06_mujoco_original_base"
        original = yaml_file(out / "configs" / "original_base.yaml", spec)
        if not (target / "status.json").exists() or not read(target / "status.json").get(
            "evaluation_completed"
        ):
            command(
                "06_mujoco_original_base",
                [
                    "sim2sim",
                    "--task-config",
                    str(original),
                    "--case-bank",
                    str(out / "test_bank.json"),
                    "--output",
                    str(target),
                ],
            )
        # The selected simple baseline is frozen as an explicit descriptor. Its
        # special action/gain law is replayed by the same MuJoCo adapter.
        descriptor = out / "selected_baseline.json"
        write_json(descriptor, baseline)
        target = out / "06_mujoco_selected_base"
        if not (target / "status.json").exists() or not read(target / "status.json").get(
            "evaluation_completed"
        ):
            command(
                "06_mujoco_selected_base",
                [
                    "sim2sim",
                    "--task-config",
                    str(base_path),
                    "--case-bank",
                    str(out / "test_bank.json"),
                    "--study-baseline",
                    str(descriptor),
                    "--output",
                    str(target),
                ],
            )
        for name, digest in frozen.items():
            if sha256(out / name) != digest:
                raise RuntimeError("Frozen policy or selection changed during testing")
        write_json(
            out / "completed.json",
            {
                "all_stages_completed": True,
                "frozen_artifacts_verified": True,
                "seeds": args.seeds,
                "development_budget": True,
                "hardware_validated": False,
            },
        )

    stages = [
        ("boundary", boundary),
        ("train", train),
        ("models", models),
        ("ablation", ablation),
        ("mechanism", mechanism),
        ("transfer", transfer),
    ]
    for name, action in stages:
        if args.stage not in ("all", name):
            continue
        marker = out / f"stage_{name}.json"
        if marker.exists() and read(marker).get("completed"):
            continue
        print("STAGE", name, flush=True)
        try:
            action()
            write_json(marker, {"completed": True})
        except BaseException as error:
            write_json(marker, {"completed": False, "error": str(error)})
            raise


if __name__ == "__main__":
    main()
