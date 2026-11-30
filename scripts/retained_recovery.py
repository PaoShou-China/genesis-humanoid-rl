"""Check retained fixed-budget controllers on the existing four-second bank.

No training, gate, online model update or automatic sampler/controller change.
The previously selected nonzero feedback remains a frozen diagnostic candidate.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

from evaluation.protocol import fingerprint
from evaluation.recovery import evaluate_bank
from humanoid.config import ROOT, task_config
from humanoid.provenance import sha256, write_json


def write_report(study, output, integration=None):
    """Publish compact evidence only after all four real evaluations finish."""
    if not json.loads((study / "status.json").read_text()).get("completed"):
        raise ValueError("A completed retained-controller check is required")
    summary = json.loads((study / "summary.json").read_text())
    if integration:
        if not json.loads((integration / "status.json").read_text()).get("completed"):
            raise ValueError("Incomplete feedback integration verification")
        checks = json.loads((integration / "checks.json").read_text())
        if not all(checks[engine]["exact_case_metrics_match"] for engine in ("genesis", "mujoco")):
            raise ValueError("Integrated feedback did not preserve frozen replay")
    output.mkdir(parents=True, exist_ok=False)
    if integration:
        write_json(output / "integration_checks.json", checks)
        shutil.copyfile(integration / "controller.yaml", output / "feedback_controller.yaml")
    elif (study / "feedback_controller.yaml").exists():
        shutil.copyfile(study / "feedback_controller.yaml", output / "feedback_controller.yaml")
    table = "\n".join(
        f"| {engine.title()} | {100 * summary[engine + '_pd']['success_rate']:.2f}% | "
        f"{100 * summary[engine + '_feedback']['success_rate']:.2f}% | "
        f"{100 * summary[engine + '_pd']['quiet_success_rate']:.2f}% / "
        f"{100 * summary[engine + '_feedback']['quiet_success_rate']:.2f}% |"
        for engine in ("genesis", "mujoco")
    )
    for name in (
        "summary.json",
        "freeze.json",
        "case_bank.json",
        "controller.yaml",
        "feedback.json",
    ):
        shutil.copyfile(study / name, output / name)
    episodes, manifests = {}, {}
    for name in ("genesis_pd", "genesis_feedback", "mujoco_pd", "mujoco_feedback"):
        episodes[name] = json.loads((study / name / "episodes.json").read_text())
        manifests[name] = json.loads((study / name / "manifest.json").read_text())
    write_json(output / "episodes.json", episodes)
    write_json(output / "run_manifests.json", manifests)
    common = f"""| Engine | PD | Frozen feedback | Quiet: PD / feedback |
| --- | ---: | ---: | ---: |
{table}
"""
    (output / "README.md").write_text(f"""# Retained recovery controllers

Fixed-controller regression check: **{summary["horizon_s"]:g} seconds**, **{summary["pushed_cases"]} pushed + {summary["quiet_cases"]} quiet cases** per controller, frozen initial states and force pulses in both engines. Coefficients were fixed before replay. No new policy was trained or tuned on this bank.

{common}

The current execution path retains calibrated PD, optional fixed-budget residual RL, the selected target-plus-failure reward, physical actuator limits and explicit replay checks. The smooth gate was removed; automatic model updates and evidence-driven sampling are not defaults. The frozen feedback is available as an optional base controller and residual-training prior. PD remains the default recovery reference; these are not RL performance gains or broad superiority claims.

This bank differs in horizon, forces and initial states from the earlier two-second check. The comparison tests portability of that candidate; it does not isolate the causal effect of episode length or establish a statistical guarantee.

[Current workflow](../../docs/ADAPTIVE_RECOVERY.md) · [Chinese report](REPORT_ZH.md) · [Outcomes](episodes.json)
""")
    (output / "REPORT_ZH.md").write_text(f"""# 保留机制与四秒复查

已移除门控。当前保留强 PD、可选的固定幅度残差 RL、目标＋失败奖励、执行器物理限制，以及冻结工况和跨引擎复验。模型更新和证据加权采样不自动进入默认流程。

本轮为 **{summary["horizon_s"]:g} 秒、{summary["pushed_cases"]} 个受推＋{summary["quiet_cases"]} 个安静工况**，两引擎使用相同初始状态和推力。反馈系数在复查前冻结，没有重训或按本工况调参。

{common}

PD 继续作为默认基准；固定非零反馈已接成可选基础控制器，并提供其上的残差 RL 配置，总目标修正不超过 0.05 rad。不把有限工况中的结果算成 RL 提升或普遍有效。此工况集与此前两秒检查的时长、推力、初始状态均不同，不能将结果变化只归因于时长。

旧门控配置会明确报错，低倾角状态下残差也按固定预算执行。历史负面数据保留，未据此宣称新的稳定性或因果辨识保证。
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bank_path = ROOT / "reports/recovery_v7/test_bank.json"
    source = ROOT / "reports/adaptive_recovery/nonzero_feedback_freeze.json"
    bank = json.loads(bank_path.read_text())
    law = json.loads(source.read_text())["law"]
    spec = task_config("H3", ROOT / "configs/tasks/h3_recovery_residual.yaml")
    feedback_spec = task_config("H3", ROOT / "configs/tasks/h3_recovery_feedback.yaml")
    # Evaluation uses an explicit frozen pulse plan rather than the train sampler.
    spec.pop("push_distribution", None)
    spec["episode_length_s"] = bank["horizon_s"]
    feedback_spec.pop("push_distribution", None)
    feedback_spec["episode_length_s"] = bank["horizon_s"]
    write_json(out / "case_bank.json", bank)
    write_json(out / "feedback.json", {"linear_rad": law})
    write_json(
        out / "freeze.json",
        {
            "case_bank_sha256": fingerprint(bank),
            "feedback_source_sha256": sha256(source),
            "feedback_rad": law,
            "feedback_controller": feedback_spec["controller"],
            "tuning_on_this_bank": False,
            "controller_deployment_changed": False,
        },
    )
    import yaml

    (out / "controller.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    (out / "feedback_controller.yaml").write_text(yaml.safe_dump(feedback_spec, sort_keys=False))
    for name, config, kwargs in (
        ("pd", spec, {"disable_residual": True}),
        ("feedback", feedback_spec, {}),
    ):
        print(f"GENESIS {name}", flush=True)
        evaluate_bank(deepcopy(config), bank, output=out / f"genesis_{name}", **kwargs)
        command = [
            sys.executable,
            "-m",
            "humanoid",
            "sim2sim",
            "--task-config",
            str(out / ("controller.yaml" if name == "pd" else "feedback_controller.yaml")),
            "--case-bank",
            str(out / "case_bank.json"),
            "--output",
            str(out / f"mujoco_{name}"),
        ]
        if name == "pd":
            command += ["--disable-residual"]
        print(f"MUJOCO {name}", flush=True)
        with (out / f"mujoco_{name}.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = {
        name: json.loads((out / name / "summary.json").read_text())
        for name in ("genesis_pd", "genesis_feedback", "mujoco_pd", "mujoco_feedback")
    }
    summary["horizon_s"] = bank["horizon_s"]
    summary["pushed_cases"] = sum(c["force_magnitude_n"] > 0 for c in bank["cases"])
    summary["quiet_cases"] = sum(c["force_magnitude_n"] == 0 for c in bank["cases"])
    summary["default_controller"] = "pd"
    summary["gate_removed"] = True
    summary["automatic_model_update"] = False
    summary["automatic_evidence_sampling"] = False
    summary["new_training_performed"] = False
    write_json(out / "summary.json", summary)
    write_json(out / "status.json", {"completed": True})
    write_report(out, out / "report")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
