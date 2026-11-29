"""Summarize the ordered recovery study, keeping training seeds independent."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from humanoid.provenance import write_json
    from evaluation.protocol import fingerprint
    from evaluation.recovery import validate_bank

    def read(path):
        return json.loads(path.read_text())

    study = args.study
    completed = read(study / "completed.json")
    if not completed.get("all_stages_completed") or not completed.get("frozen_artifacts_verified"):
        raise ValueError("Study is incomplete or frozen artifacts changed")
    args.output.mkdir(parents=True, exist_ok=True)
    # Keep the public report reviewable without the large checkpoint archive.
    for name in (
        "design.json",
        "calibration_bank.json",
        "validation_bank.json",
        "test_bank.json",
        "training_spec.json",
        "reward_selection.json",
        "baseline_selection.json",
        "freeze.json",
        "completed.json",
    ):
        write_json(args.output / name, read(study / name))
    banks = {
        fingerprint(bank): validate_bank(bank)
        for bank in [
            read(study / name)
            for name in ("calibration_bank.json", "validation_bank.json", "test_bank.json")
        ]
    }
    raw, pulse_audit = {}, {}
    for directory in sorted(study.iterdir()):
        if directory.is_dir() and (directory / "episodes.json").exists():
            raw[directory.name] = {
                path.stem: read(path)
                for path in (
                    directory / "episodes.json",
                    directory / "summary.json",
                    directory / "manifest.json",
                    directory / "residual_diagnostics.json",
                    directory / "status.json",
                )
                if path.exists()
            }
            run = raw[directory.name]
            bank = banks[run["manifest"]["bank_sha256"]]
            if len(run["episodes"]) != len(bank["cases"]):
                raise ValueError(f"Missing first episodes in {directory.name}")
            full_errors = []
            for row, case in zip(run["episodes"], bank["cases"], strict=True):
                if row.get("case_id", row.get("episode")) != case["id"]:
                    raise ValueError("Case identity mismatch")
                expected = case["force_magnitude_n"] * case["duration_s"]
                actual = row.get("actual_impulse_ns", row.get("impulse_magnitude_ns"))
                if actual is None or actual < 0 or actual > expected + 1e-4:
                    raise ValueError("Invalid accumulated push impulse")
                if row["duration_s"] + 1e-5 >= case["start_s"] + case["duration_s"]:
                    full_errors.append(abs(actual - expected))
                    if full_errors[-1] > 1e-4:
                        raise ValueError("Full pulse was not applied")
            pulse_audit[directory.name] = {
                "cases": len(run["episodes"]),
                "max_full_pulse_error_ns": max(full_errors, default=0.0),
            }
    write_json(args.output / "runs.json", raw)
    write_json(args.output / "pulse_audit.json", pulse_audit)
    seeds = completed["seeds"]
    selection = read(study / "reward_selection.json")
    baseline = read(study / "baseline_selection.json")
    chosen = selection["selected"]["variant"]
    validation = []
    for variant in ("target", "effort", "full"):
        prefix = "02" if variant == "full" else "04"
        values = [
            read(study / f"{prefix}_validation_{variant}_seed{s}" / "summary.json") for s in seeds
        ]
        rates = [v["success_rate"] for v in values]
        validation.append(
            {
                "variant": variant,
                "n_training_seeds": len(rates),
                "seed_rates": rates,
                "mean": mean(rates),
                "std": stdev(rates) if len(rates) > 1 else None,
            }
        )
    frozen = []
    for engine, pattern in (("Genesis", "06_test_residual_seed{}"), ("MuJoCo", "06_mujoco_seed{}")):
        values = [read(study / pattern.format(s) / "summary.json") for s in seeds]
        rates = [v["success_rate"] for v in values]
        frozen.append(
            {
                "engine": engine,
                "seed_rates": rates,
                "mean": mean(rates),
                "std": stdev(rates) if len(rates) > 1 else None,
            }
        )
    base_gen = read(study / "06_test_original_base" / "summary.json")
    base_mu = read(study / "06_mujoco_original_base" / "summary.json")
    selected_gen = read(study / "06_test_selected_base" / "summary.json")
    selected_mu = read(study / "06_mujoco_selected_base" / "summary.json")
    models = []
    for name in ("implicit", "delay_limit", "bam"):
        models.append(
            {
                "model": name,
                "base": read(study / f"03_model_{name}_base" / "summary.json"),
                "residual": read(study / f"03_model_{name}_residual" / "summary.json"),
            }
        )
    boundary = read(study / "01_pd_boundary" / "summary.json")
    failure_patterns = {}
    for name in ("02_validation_base", *[f"02_validation_full_seed{s}" for s in seeds]):
        rows = read(study / name / "episodes.json")
        failed = [row for row in rows if not row["success"]]
        failure_patterns[name] = {
            "failed_cases": len(failed),
            "terminated": sum(row["terminated"] for row in failed),
            "no_recovery": sum(row["recovery_s"] is None for row in failed),
        }
    summary = {
        "design": read(study / "design.json"),
        "boundary": boundary,
        "reward_ablation": validation,
        "selected_reward": chosen,
        "model_sensitivity_first_seed": models,
        "baseline_selection": baseline,
        "validation_failure_patterns": failure_patterns,
        "frozen_residual_test": frozen,
        "original_base_test": {"Genesis": base_gen, "MuJoCo": base_mu},
        "selected_base_test": {"Genesis": selected_gen, "MuJoCo": selected_mu},
        "no_hardware_fidelity_claim": True,
        "limitations": [
            "Small CPU development budget; no convergence claim",
            "Episodes sharing one policy are not independent training seeds",
            "BAM parameters are illustrative; model sensitivity is not realism validation",
            "Case banks cover a finite force/direction/initial-state grid",
            "Energy on failed episodes is duration-confounded; no energy superiority claim",
        ],
    }
    write_json(args.output / "summary.json", summary)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    force = [float(k) for k in boundary["by_force"] if float(k) > 0]
    axes[0].plot(
        force, [boundary["by_force"][str(f)]["success_rate"] for f in force], "o-", color="#315a7b"
    )
    axes[0].set(
        xlabel="Force (N), 0.12 s pulse",
        ylabel="Pushed-case success",
        title="PD calibration grid",
        ylim=(-0.05, 1.05),
    )
    axes[1].bar(
        range(3),
        [x["mean"] for x in validation],
        yerr=[x["std"] or 0 for x in validation],
        capsize=4,
        color="#658ca6",
    )
    axes[1].set(
        xticks=range(3),
        xticklabels=["Target", "+ Effort", "+ Slew"],
        title="Validation reward ablation",
        ylim=(0, 1.05),
    )
    x = np.arange(2)
    axes[2].bar(
        x - 0.24,
        [base_gen["success_rate"], base_mu["success_rate"]],
        width=0.24,
        label="Original PD",
        color="#b0b6bb",
    )
    axes[2].bar(
        x,
        [selected_gen["success_rate"], selected_mu["success_rate"]],
        width=0.24,
        label="Selected simple",
        color="#81a49a",
    )
    axes[2].bar(
        x + 0.24,
        [r["mean"] for r in frozen],
        yerr=[r["std"] or 0 for r in frozen],
        width=0.24,
        capsize=3,
        label="Residual RL",
        color="#315a7b",
    )
    axes[2].set(
        xticks=x, xticklabels=["Genesis", "MuJoCo"], title="Frozen diagonal test", ylim=(0, 1.05)
    )
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(args.output / "recovery_study.svg")
    plt.close(fig)
    table = "\n".join(
        f"| {row['variant']} | {row['seed_rates']} | {row['mean']:.3f} ± {(row['std'] or 0):.3f} |"
        for row in validation
    )
    result = "\n".join(
        f"| {row['engine']} | {row['seed_rates']} | {row['mean']:.3f} ± {(row['std'] or 0):.3f} |"
        for row in frozen
    )
    model_table = "\n".join(
        f"| {row['model']} | {row['base']['success_rate']:.3f} | {row['residual']['success_rate']:.3f} |"
        for row in models
    )
    mechanism_table = "\n".join(
        f"| {row['name']} | {row['summary']['success_rate']:.3f} | {row['summary']['quiet_success_rate']:.3f} |"
        for row in baseline["candidates"]
    )
    (args.output / "README.md").write_text(
        f"""# H3按序改进：开发实验结果

完成三种奖励、三个独立种子的9次短训练。当前CPU预算下，残差RL没有显示出超过强PD的恢复成功率；保留原PD默认标定。验证选择了最简的target奖励，但不据此声称奖励普遍最优或策略已经收敛。

原始逐案例结果、配置与源码快照哈希见[runs.json](runs.json)；冻结初态和推扰见三份bank.json。完整权重、原始日志与源码快照随运行产物包保留。

## 1. PD边界与训练

先扫描原有强PD基准，再固定训练、验证、测试案例库。每个方法重放相同q/dq/root/方向/时刻/冲量，而非仅使用相同seed。校准无推扰成功率为{boundary["quiet_success_rate"]:.3f}；已测网格中连续通过全部方向的最大力为{boundary["all_direction_force_limit_n"]:.0f}N，脉宽0.12s。这不是连续空间鲁棒性保证。

训练种子{seeds}，每run预算{summary["design"]["transitions_per_run"]} transitions；随机水平推扰带渐进强度。H3关闭随机episode时钟初始化，避免跳过首轮推扰。只是CPU开发预算，未宣称收敛。

## 2. 动力学模型

固定第一个种子的策略，在隐式PD、带命令延迟/速度限制的显式PD、BAM示例模型上同时比较基准和残差。详细分项见summary.json；BAM不是已辨识真机模型，不能将模型差异解释为真实精度差异。

| 模型 | PD成功率 | 固定残差策略成功率 |
|---|---|---|
{model_table}

名义显式PD的验证成功率为{read(study / "02_validation_base" / "summary.json")["success_rate"]:.3f}。各模式的力矩积分、电气与摩擦处理不同，能耗读数不能用于判断模型真实性。

## 3. 奖励消融

所有variant保留相同失败事件，只改变两个小成本；同网络、同训练预算、独立训练seed。

| Variant | 每训练seed验证成功率 | 均值±训练seed样本SD |
|---|---|---|
{table}

验证选择为 **{chosen}**；成功率、安静稳定性相同时选择更少成本。测试结果未用于选择奖励。

## 4. 残差机制

比较固定增益8/16/32、两种简单增益调度，以及从第一个seed验证rollout拟合的常量偏置和五特征线性反馈。后两者测试可压缩性，不是独立设计的最优传统控制器。验证选择的简单基准为 **{baseline["selected"]["name"]}**；常量项占残差位置平方幅值的比例为{baseline["diagnostics"]["constant_energy_fraction"]:.3f}。

所有候选与失败均保留。失败episode更短，平均能耗可能偏低，因此不据此声称节能优势。

| 简单对照 | 推扰成功率 | 安静成功率 |
|---|---|---|
{mechanism_table}

原PD与full残差三个种子的验证失败分类见summary.json中的validation_failure_patterns。若失败都是实际跌倒，应把后续重点放在恢复控制能力，不能仅通过放宽成功阈值提升分数。

## 5. 冻结跨引擎测试

冻结策略文件哈希、奖励/基准选择文件及测试库后，才执行新的对角方向与初始状态。测试与训练有相同方向支持，不称为严格分布外方向泛化；不同动力学/引擎检验另行标注。

| 引擎 | 每训练seed推扰案例成功率 | 均值±训练seed样本SD |
|---|---|---|
{result}

原PD：Genesis {base_gen["success_rate"]:.3f}，MuJoCo {base_mu["success_rate"]:.3f}。
验证选定简单基准：Genesis {selected_gen["success_rate"]:.3f}，MuJoCo {selected_mu["success_rate"]:.3f}。

冻结文件在测试结束后哈希复核通过。跨引擎重放初始条件不消除接触求解器/数值差异，也不证明真机迁移。共享策略的episode不作为独立训练seed，不提供伪显著性结论。

![开发实验结果](recovery_study.svg)
""",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected_reward": chosen,
                "selected_baseline": baseline["selected"]["name"],
                "test": frozen,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
