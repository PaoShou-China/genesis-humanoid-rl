"""Summarize completed recovery experiments without upgrading their claims."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from algorithms.recovery_adaptation import compare_model_hypotheses
from humanoid.provenance import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refinement", type=Path)
    parser.add_argument("--cross-engine", type=Path)
    args = parser.parse_args()
    source, out = args.study, args.output

    def read(name):
        return json.loads((source / name).read_text())

    if not read("status.json").get("completed"):
        raise ValueError("A completed real-physics study is required")
    out.mkdir(parents=True, exist_ok=False)
    summary, design = read("summary.json"), read("design.json")
    rates = {}
    rows = {}
    for directory in sorted(source.iterdir()):
        if directory.is_dir() and (directory / "episodes.json").exists():
            rows[directory.name] = read(f"{directory.name}/episodes.json")
            rates[directory.name] = read(f"{directory.name}/summary.json")
    refinement = None
    if args.refinement:
        refinement = json.loads((args.refinement / "summary.json").read_text())
        if refinement["source_summary_sha256"] != sha256(source / "summary.json"):
            raise ValueError("Refinement belongs to another source study")
        for directory in sorted(args.refinement.iterdir()):
            if directory.is_dir() and (directory / "episodes.json").exists():
                rows[directory.name] = json.loads((directory / "episodes.json").read_text())
                rates[directory.name] = json.loads((directory / "summary.json").read_text())
        summary["diagnoses"] = refinement["diagnoses"]
        summary["intervention_decision"] = refinement["intervention_decision"]
        summary["costs"].update(refinement["costs"])
    cross_engine = {}
    if args.cross_engine:
        for name in ("fixed", "gate"):
            folder = args.cross_engine / name
            if not json.loads((folder / "status.json").read_text()).get("evaluation_completed"):
                raise ValueError("Incomplete cross-engine evaluation")
            rate = json.loads((folder / "summary.json").read_text())
            if rate["bank_sha256"] != read("design.json")["heldout_bank_hash"]:
                raise ValueError("Cross-engine evaluation uses another bank")
            cross_engine[name] = rate
            rows[f"mujoco_{name}"] = json.loads((folder / "episodes.json").read_text())
    signals = Counter(signal for d in summary["diagnoses"] for signal in d["signals"])
    predictions = Counter(d["prediction"]["status"] for d in summary["diagnoses"])
    losses = summary["prediction_comparison"]["paired_normalized_mse"]
    hypotheses = [
        {
            "case_id": before["case_id"],
            **compare_model_hypotheses(
                {"nominal_delay": before, "changed_delay": after}, reference="nominal_delay"
            ),
        }
        for before, after in zip(
            summary["prediction_comparison"]["before"],
            summary["prediction_comparison"]["after"],
            strict=True,
        )
    ]
    model_loss = {name: float(np.mean([r[name] for r in losses])) for name in ("before", "after")}
    # All confirmations must agree with their discovery case identifiers.
    confirmations = []
    for name, data in rows.items():
        if name.startswith("witness_replay_"):
            original = rows["search_" + name.removeprefix("witness_replay_")]
            confirmations.append(
                all(
                    a["case_id"] == b["case_id"] and a["success"] == b["success"]
                    for a, b in zip(original, data, strict=True)
                )
            )
    compact = {
        "design": design,
        "rates": rates,
        "diagnostic_signals": dict(signals),
        "prediction_statuses": dict(predictions),
        "prediction_mean_normalized_mse": model_loss,
        "witness_replays_match": all(confirmations),
        "study_summary": summary,
        "refinement": refinement,
        "cross_engine": cross_engine,
        "model_hypothesis_comparison": hypotheses,
    }
    write_json(out / "summary.json", compact)
    write_json(out / "episodes.json", rows)
    for name in (
        "design.json",
        "freeze.json",
        "development_bank.json",
        "calibration_bank.json",
        "heldout_bank.json",
        "uniform_training.yaml",
        "evidence_training.yaml",
        "ppo.yaml",
    ):
        if (source / name).exists():
            shutil.copyfile(source / name, out / name)
    manifest = {
        str(path.relative_to(source)): sha256(path)
        for path in sorted(source.rglob("manifest.json"))
    }
    for prefix, folder in (("refinement", args.refinement), ("cross_engine", args.cross_engine)):
        if folder:
            manifest.update(
                {
                    f"{prefix}/{path.relative_to(folder)}": sha256(path)
                    for path in sorted(folder.rglob("manifest.json"))
                }
            )
    write_json(out / "run_manifest_hashes.json", manifest)
    labels = {
        "heldout_policy": "Genesis: PD reference",
        "heldout_uniform": "Genesis: uniform PPO",
        "heldout_evidence": "Genesis: evidence-weighted PPO",
        "heldout_feedback": "Genesis: frozen feedback candidate",
        "heldout_nonzero_fixed": "Genesis: nonzero feedback",
        "heldout_nonzero_gate": "Genesis: feedback + smooth gate",
    }
    table = "\n".join(
        f"| {labels[name]} | {100 * rate['success_rate']:.2f}% | {100 * rate['quiet_success_rate']:.2f}% |"
        for name, rate in rates.items()
        if name
        in (
            "heldout_policy",
            "heldout_uniform",
            "heldout_evidence",
            "heldout_feedback",
            "heldout_nonzero_fixed",
            "heldout_nonzero_gate",
        )
    )
    table += "\n" + "\n".join(
        f"| MuJoCo nonzero {name} | {100 * rate['success_rate']:.2f}% | {100 * rate['quiet_success_rate']:.2f}% |"
        for name, rate in cross_engine.items()
    )
    if refinement:
        write_json(out / "refinement.json", refinement)
        shutil.copyfile(args.refinement / "freeze.json", out / "nonzero_feedback_freeze.json")
    corrected = bool(refinement and refinement["original_gate_comparison_was_zero"])
    correction_en = (
        "An initial zero-feedback gate comparison was vacuous. The nonzero-feedback results "
        "use corrected development-only selection and separate physical replays; expanded-cap "
        "trials and diagnosis were updated consistently. Original records are retained."
        if corrected
        else "The current runtime uses a fixed residual budget and has no authority gate."
    )
    correction_zh = (
        "初次开发选择在并列时选中了零残差，使门控对照失去意义。已按开发集成绩选择非零反馈，"
        "单独重跑门控和扩大权限对照，并更新辨识结论；原始记录保留。"
        if corrected
        else "当前执行流程使用固定残差预算，已移除门控。"
    )
    transitions = sum(cost.get("transitions", 0) for cost in summary["costs"].values())
    simulation = sum(
        cost.get("simulated_control_transitions", 0) for cost in summary["costs"].values()
    )
    english = f"""# Recovery adaptation: execution evidence

A CPU development check of diagnosis and optional evidence-conditioned training. This run uses a **{design["horizon_s"]:g}-second horizon**, {design["search_candidates"]} feedback candidates (including zero), one training seed, and {design["train_iterations"]} PPO iterations per sampler. Zero iterations means no new policy training. It does not establish convergence, a recovery-performance advantage, causal dynamics identification, or formal stability.

| Heldout controller | Pushed success | Quiet success |
| --- | ---: | ---: |
{table}

- Diagnostic signals: `{dict(signals)}`; prediction statuses: `{dict(predictions)}`.
- Empirically separated dynamics hypotheses: **{sum(r["supported_candidate"] is not None for r in hypotheses)} / {len(hypotheses)}**. Overlapping candidate predictions remain ambiguous.
- Independently reset witness replays match discovery outcomes: **{all(confirmations)}**.
- Evidence sampler differs from uniform: **{not summary["uniform_and_evidence_equal"]}**.
- Changed-delay predictor MSE, with a common nominal normalization: **{model_loss["before"]:.6g} → {model_loss["after"]:.6g}**. Prediction improvement is not closed-loop improvement.
- Automatic intervention: **{summary["intervention_decision"]["selected"]}**. The small structured bank does not meet the independence assumption for an intervention confidence certificate.
- Training transitions: **{transitions:,}**; recorded evaluation control transitions: **{simulation:,}**. Search and replay costs are included in `summary.json`.

{correction_en} No method was promoted to the default. MuJoCo transition costs are not included in the Genesis total above.

Each heldout evaluation contains **8 pushed and 4 quiet cases**. The nonzero feedback is selected from a small feedback library, not learned by RL. A compatible prediction check does not establish unchanged dynamics: the tested two-physics-step delay change is only 4 ms. Archived gate results, when present, describe the removed implementation.

The history diagnostic uses simulator-known external force as context. It is not a hardware-ready identifier. Expanded-cap positive witnesses do not prove smaller-cap infeasibility. No invariant G1 neighborhood has been proved. Original PD remains the default.

[Method](../../docs/ADAPTIVE_RECOVERY.md) · [Chinese report](REPORT_ZH.md) · [Per-case outcomes](episodes.json) · [Complete summary](summary.json)
"""
    (out / "README.md").write_text(english)
    chinese = f"""# 辨识—决策—恢复控制：本轮实测

本轮记录真实 Genesis G1 仿真、恢复轨迹复验与执行器延迟变化后的模型检查。训练迭代数大于零时，另外执行均匀/证据加权两种采样的等预算 PPO 检查。表中 MuJoCo 行为独立引擎回放，其余行为 Genesis。

条件：CPU，单训练种子，每种采样 {design["train_iterations"]} 次 PPO 更新，单回合 {design["horizon_s"]:g} 秒；开发与对角推力测试使用不同初始状态。短回合只用于调试，不能作为完整恢复能力或收敛结论。

| 留出测试控制器 | 受推成功率 | 安静工况成功率 |
| --- | ---: | ---: |
{table}

## 去伪存真的结果

- 辨识信号：`{dict(signals)}`。模型检查状态：`{dict(predictions)}`。模型失配不等于辨识出了物理参数变化；证据不足保留未知。
- 动力学候选能够经验区分的工况：**{sum(r["supported_candidate"] is not None for r in hypotheses)} / {len(hypotheses)}**。候选预测均能解释观测时，保留歧义。
- 恢复轨迹独立重置后的复验与发现结果一致：**{all(confirmations)}**。只承认成功复验的正证据，不将搜索失败解释成不可恢复。
- 证据加权是否实际改变训练分布：**{not summary["uniform_and_evidence_equal"]}**。没有恢复见证时保持原分布，不制造虚假的自适应效果。
- 延迟变化后，独立检查集上的共同归一化预测 MSE：**{model_loss["before"]:.6g} → {model_loss["after"]:.6g}**。这仅衡量预测，不计作控制性能提升。
- 干预选择：**{summary["intervention_decision"]["selected"]}**。结构化小样本不能用于独立样本置信保证，未自动部署干预。
- 两种采样总训练转移 **{transitions:,}**；搜索、复验与评估记录的控制转移 **{simulation:,}**。具体计算成本保存在 summary.json。
- {correction_zh} MuJoCo 转移不计入上面的 Genesis 统计。

每组留出测试为 **8 个受推工况＋4 个安静工况**。非零反馈来自有限候选搜索，不能将其改善算作 RL 的收益。模型检查通过也不代表动力学没有变化：本次延迟变化仅为 4 ms。若表中包含门控结果，它们属于已移除实现的历史记录。

## 当前能够与不能够主张的内容

已接入三个研究问题所需的基线机制和可复现实验接口。尚未证明三项创新成立，也未建立全身系统的因果可辨识条件、最优在线三选一决策或大扰动稳定性保证。模型更新尚未接入预测控制器，不能把它的预测改善说成恢复收益。

是否保留各部分，取决于更长回合、多种子、等总预算的后续对照结果；当前原始 PD 默认方案不变。
"""
    (out / "REPORT_ZH.md").write_text(chinese)
    print(out.resolve())


if __name__ == "__main__":
    main()
