"""Matched-budget baseline, initial-policy value warmup and base-value warmup.

Short CPU runs check the mechanism and accounting. They do not establish
convergence, robust learning improvements or novelty of critic pretraining.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from algorithms.value_anchor import matched_budget
from evaluation.protocol import fingerprint
from evaluation.recovery import case_bank, evaluate_bank
from humanoid.config import ROOT, read_yaml, task_config
from humanoid.provenance import sha256, write_json


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--total-iterations", type=int, default=300)
    parser.add_argument("--warmup-iterations", type=int, default=25)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.num_envs < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("At least two environments and unique seeds required")
    import torch
    import yaml

    torch.set_num_threads(4)
    cfg = read_yaml(ROOT / "configs/algorithms/ppo_residual.yaml")
    plan = matched_budget(
        args.total_iterations,
        args.warmup_iterations,
        rollout_steps=cfg["num_steps_per_env"],
        num_envs=args.num_envs,
        epochs=cfg["num_learning_epochs"],
        minibatches=cfg["num_mini_batches"],
    )
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = task_config("H3", ROOT / "configs/tasks/h3_recovery_feedback_residual.yaml")
    # Warmup collection must not advance a force curriculum for only some arms.
    spec["push_distribution"]["curriculum_steps"] = 0
    bank = case_bank([60.0, 90.0], seed=19300, diagonal=True, repeats=2)
    (out / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    ppo = deepcopy(cfg)
    ppo["save_interval"] = max(1, args.total_iterations)
    (out / "ppo.yaml").write_text(yaml.safe_dump(ppo, sort_keys=False))
    write_json(out / "evaluation_bank.json", bank)
    write_json(
        out / "design.json",
        {
            "budget": plan,
            "seeds": args.seeds,
            "curriculum_disabled_for_all_arms": True,
            "evaluation_bank_hash": fingerprint(bank),
            "warmup_target_bootstrap": "frozen initial critic at continuing-task cutoffs",
            "finite_mc_targets_claimed": False,
            "training_device": args.device,
            "three_arms": ["baseline", "initial", "base"],
            "convergence_claimed": False,
        },
    )
    runs, checkpoints = {}, {}
    for seed in args.seeds:
        for arm in ("baseline", "initial", "base"):
            label = f"{arm}_seed{seed}"
            run = out / label
            command = [
                sys.executable,
                "-m",
                "humanoid",
                "train",
                "--task",
                "H3",
                "--task-config",
                str(out / "task.yaml"),
                "--ppo-config",
                str(out / "ppo.yaml"),
                "--num-envs",
                str(args.num_envs),
                "--seed",
                str(seed),
                "--device",
                args.device,
                "--iterations",
                str(
                    plan["baseline_joint_iterations"]
                    if arm == "baseline"
                    else plan["warm_joint_iterations"]
                ),
                "--training-reset-seed",
                str(200000 + seed),
                "--output",
                str(run),
            ]
            if arm != "baseline":
                command += [
                    "--critic-warmup",
                    arm,
                    "--warmup-steps",
                    str(plan["warm_vector_steps"]),
                    "--warmup-updates",
                    str(plan["warm_optimizer_steps"]),
                    "--warmup-batch-size",
                    str(plan["warm_batch_size"]),
                    "--warmup-seed",
                    str(100000 + seed),
                ]
            print(f"TRAINING {label}", flush=True)
            start = time.perf_counter()
            with (out / f"{label}.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            accounting = read(run / "training_accounting.json")
            if (
                accounting["warmup_transitions"] + accounting["joint_transitions"]
                != plan["total_training_transitions"]
                or accounting["warmup_optimizer_steps"] + accounting["joint_optimizer_steps"]
                != plan["total_optimizer_steps"]
            ):
                raise RuntimeError("Training budget mismatch")
            runs[label] = {
                "accounting": accounting,
                "wall_seconds": time.perf_counter() - start,
                "anchor": read(run / "value_anchor.json") if arm != "baseline" else None,
            }
            bundle = out / f"{label}_export"
            with (out / f"{label}_export.log").open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "humanoid",
                        "export",
                        "--checkpoint",
                        str(run / "model_final.pt"),
                        "--output",
                        str(bundle),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            checkpoints[label] = sha256(bundle / "policy.pt")
        hashes = [
            runs[f"{arm}_seed{seed}"]["accounting"]["initial_model_hashes"]
            for arm in ("baseline", "initial", "base")
        ]
        if not all(h == hashes[0] for h in hashes):
            raise RuntimeError("Study arms did not start with identical model weights")
    write_json(
        out / "freeze.json",
        {
            "policies": checkpoints,
            "evaluation_bank_hash": fingerprint(bank),
            "no_selection_on_evaluation": True,
        },
    )
    results = {}
    for label in runs:
        print(f"EVALUATING {label}", flush=True)
        results[label], _ = evaluate_bank(
            spec,
            bank,
            output=out / f"evaluation_{label}",
            actor_path=out / f"{label}_export" / "policy.pt",
        )
        if sha256(out / f"{label}_export" / "policy.pt") != checkpoints[label]:
            raise RuntimeError("Frozen actor changed during evaluation")
    summary = {
        "budget": plan,
        "seeds": args.seeds,
        "runs": runs,
        "evaluation": results,
        "single_seed_pilot": len(args.seeds) == 1,
        "performance_improvement_established": False,
        "hardware_validated": False,
    }
    write_json(out / "summary.json", summary)
    write_json(out / "status.json", {"completed": True})
    write_report(out, out / "report")
    print(
        json.dumps(
            {"output": str(out), "rates": {k: v["success_rate"] for k, v in results.items()}}
        )
    )


def write_report(study, output):
    if not read(study / "status.json").get("completed"):
        raise ValueError("A completed study is required")
    output.mkdir(parents=True, exist_ok=False)
    summary = read(study / "summary.json")
    for name in (
        "summary.json",
        "design.json",
        "freeze.json",
        "evaluation_bank.json",
        "task.yaml",
        "ppo.yaml",
    ):
        shutil.copyfile(study / name, output / name)
    episodes = {
        label: read(study / f"evaluation_{label}" / "episodes.json") for label in summary["runs"]
    }
    write_json(output / "episodes.json", episodes)
    table = "\n".join(
        f"| {label} | {100 * result['success_rate']:.2f}% | {100 * result['quiet_success_rate']:.2f}% |"
        for label, result in summary["evaluation"].items()
    )
    losses = "\n".join(
        f"| {label} | {run['anchor']['fit']['before']['validation']['mse']:.6g} | {run['anchor']['fit']['after']['validation']['mse']:.6g} |"
        for label, run in summary["runs"].items()
        if run["anchor"]
    )
    text = f"""# PPO value initialization: execution evidence

Three arms: ordinary residual PPO, value pretraining from the frozen initial stochastic policy, and value pretraining from the base controller. Each arm uses {summary["budget"]["total_training_transitions"]} training transitions and {summary["budget"]["total_optimizer_steps"]} optimizer steps per seed. Actor-update counts and FLOPs differ by design. Seeds: {summary["seeds"]}. The small CPU budget is an execution check, not a convergence experiment.

| Arm | Pushed success | Quiet success |
| --- | ---: | ---: |
{table}

| Value warmup arm | Validation MSE before | Validation MSE after |
| --- | ---: | ---: |
{losses}

Validation errors are relative to each arm's own fixed bootstrapped targets and cannot be compared as common-policy true value errors across arms. Continuing-task timeouts and collection cutoffs bootstrap from actual pre-reset observations using the frozen initial critic; these are not exact Monte Carlo labels. Whole environment slots form disjoint fitting/validation partitions.

Actor weights remain unchanged during pretraining. Its optimizer is separate from PPO; the PPO rollout buffer stays empty, and fresh trajectories are collected before actor updates. No model update, residual gate or LayerNorm was introduced. This is explicit critic initialization inspired by data anchoring, not a reproduction of DAWN's SAC procedure or a new algorithmic novelty claim.

[Method](../../docs/PPO_VALUE_ANCHOR.md) · [Chinese report](REPORT_ZH.md)
"""
    (output / "README.md").write_text(text)
    (output / "REPORT_ZH.md").write_text(f"""# PPO 基础策略价值锚点试运行

已实现普通 PPO、初始随机策略数据预训练 critic、基础控制器数据预训练 critic 三组对照。每组每种子训练转移 {summary["budget"]["total_training_transitions"]}、优化步骤 {summary["budget"]["total_optimizer_steps"]}；actor 更新次数不同，未声称 FLOPs 相同。种子：{summary["seeds"]}。

| 组别 | 受推成功率 | 安静成功率 |
| --- | ---: | ---: |
{table}

| 预训练组 | 验证 MSE：训练前 | 验证 MSE：训练后 |
| --- | ---: | ---: |
{losses}

MSE 只说明对本组固定目标的拟合变化，不能跨组解释成同一策略的真实价值误差。时间截断和采集结束使用重置前观测及冻结初始 critic 补尾，不把 reset 后状态接到上一回合，也不宣称截断目标是精确 MC 回报。

预训练不改变 actor、不使用 PPO 优化器、不向 PPO rollout buffer 写入数据；随后重新采样进行普通 PPO 更新。没有加入门控或 LayerNorm。当前短预算为执行检查，尚未建立性能提升、收敛或新颖性结论。
""")


if __name__ == "__main__":
    main()
