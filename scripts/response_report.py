"""Publish a short, evidence-bounded report of response consolidation and refinement."""

import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--refinement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--integrity", type=Path)
    parser.add_argument("--test-log", type=Path)
    args = parser.parse_args()
    from humanoid.provenance import write_json, sha256

    def read(path):
        return json.loads(path.read_text())

    for root in (args.study, args.refinement):
        if not read(root / "status.json").get("completed"):
            raise ValueError("Both real-dynamics experiments must be complete")
    local, refined = read(args.study / "summary.json"), read(args.refinement / "summary.json")
    if any(
        sha256(args.refinement / name) != digest
        for name, digest in read(args.refinement / "freeze.json").items()
    ):
        raise ValueError("Frozen selection or test inputs changed")
    args.output.mkdir(parents=True, exist_ok=True)
    integrity = None
    if args.integrity:
        if not read(args.integrity / "status.json").get("completed"):
            raise ValueError("Canonical execution check is incomplete")
        integrity = read(args.integrity / "summary.json")
    summary = {
        "integrity": integrity,
        "local_assay": local,
        "refinement": refined,
        "interpretation": "Existing-actor consolidation study, not a new PPO learning result",
    }
    write_json(args.output / "summary.json", summary)
    for name in ("selection.json", "test_bank.json", "freeze.json", "manifest.json"):
        write_json(args.output / name, read(args.refinement / name))
    for name in ("calibration_bank.json", "validation_bank.json", "frozen_coefficients.json"):
        write_json(args.output / name, read(args.study / name))
    import numpy as np

    arrays = np.load(args.study / "responses.npz", allow_pickle=False)
    audit = {}
    dimension = len(local["coefficients"]["response"])
    gram, rhs = np.zeros((dimension, dimension)), np.zeros(dimension)
    for name in local["validation"]:
        matrix, vector = arrays[f"{name}_D"], arrays[f"{name}_v"]
        g, b = matrix.T @ matrix, matrix.T @ vector
        gram += g
        rhs += b
        audit[name] = {
            "gram": g.tolist(),
            "rhs": b.tolist(),
            "target_squared_norm": float(vector @ vector),
        }
    refit = np.linalg.pinv(gram, rcond=1e-12) @ rhs
    np.testing.assert_allclose(refit, local["coefficients"]["response"], rtol=1e-8, atol=1e-10)
    audit["pooled"] = {"gram": gram.tolist(), "rhs": rhs.tolist(), "coefficients": refit.tolist()}
    write_json(args.output / "projection_audit.json", audit)
    rows = {}
    for directory in sorted(args.refinement.iterdir()):
        if directory.is_dir() and (directory / "episodes.json").exists():
            rows[directory.name] = {
                p.stem: read(p)
                for p in (
                    directory / "episodes.json",
                    directory / "summary.json",
                    directory / "manifest.json",
                )
            }
    write_json(args.output / "episodes.json", rows)
    integrity_text = ""
    if integrity:
        values = "\n".join(
            f"| {name} | {d['naive_max_response_error']:.6g} | {d['canonical_max_response_error']:.6g} |"
            for name, d in integrity.items()
        )
        integrity_text = (
            "## Numerical execution improvement\n\n"
            "In float32, adding and subtracting a transferred control component can alter the composed action and its trajectory. "
            "The improved executor retains the original total directly while the neural branch remains active. "
            "The following paired real-dynamics checks compare both paths; this fixes execution equivalence, not task performance.\n\n"
            "| Configuration | Naive max response error | Canonical max response error |\n"
            "|---|---:|---:|\n" + values + "\n"
        )
    local_lines = []
    for model, values in local["validation"].items():
        a, b = values["action"]["response_rmse"], values["response"]["response_rmse"]
        local_lines.append(f"| {model} | {a:.5f} | {b:.5f} |")
    relative_changes = {
        model: (1 - values["response"]["response_rmse"] / values["action"]["response_rmse"]) * 100
        for model, values in local["validation"].items()
    }
    comparison = "; ".join(
        f"{name}: {value:+.2f}% RMSE reduction" for name, value in relative_changes.items()
    )
    test_lines = []
    for engine, values in refined["results"].items():
        test_lines.append(
            "| "
            + " | ".join(
                [
                    engine,
                    *[
                        f"{100 * values[name]['success_rate']:.2f}%"
                        for name in ("pd", "teacher", "action", "response", "guarded")
                    ],
                ]
            )
            + " |"
        )
    decision = refined["calibration_decision"]
    action = (
        f"Prune the neural branch using **{decision['selected']}**."
        if decision["prune"]
        else "**Retain the neural branch.** No candidate met the calibration gate; guarded results explicitly alias the unchanged teacher."
    )
    lead = (
        "The nonlinear calibration gate retained the complete teacher; direct pruning reduced recovery success on this test bank."
        if not decision["prune"]
        else "The calibration gate selected a simple controller; its held-out rates are reported below."
    )
    full_steps = sum(
        round(row["duration_s"] / 0.02) for run in rows.values() for row in run["episodes"]
    )
    short_cases = (
        len(read(args.study / "calibration_bank.json")["cases"])
        * len(local["validation"])
        * (
            4
            + 2 * len(local["coefficients"]["action"])
            + 5
            + 2
            + len(read(args.refinement / "selection.json")["candidates"])
            + (3 if integrity else 0)
        )
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), constrained_layout=True)
    x = np.arange(2)
    for offset, name, color in ((-0.18, "action", "#aebbc6"), (0.18, "response", "#356e92")):
        axes[0].bar(
            x + offset,
            [d[name]["response_rmse"] for d in local["validation"].values()],
            width=0.36,
            label=name,
            color=color,
        )
    axes[0].set(
        xticks=x,
        xticklabels=["Explicit PD", "Delay / speed"],
        ylabel="Normalized response RMSE",
        title="Local unseen-case response fit",
    )
    axes[0].set_ylim(
        0,
        max(
            values[method]["response_rmse"]
            for values in local["validation"].values()
            for method in ("action", "response")
        )
        * 1.28,
    )
    axes[0].legend(frameon=False)
    methods = ["pd", "teacher", "action", "response", "guarded"]
    for i, (engine, values) in enumerate(refined["results"].items()):
        axes[1].plot(
            range(5),
            [values[n]["success_rate"] for n in methods],
            "o-",
            label=engine,
            color=["#356e92", "#4b947d"][i],
        )
    axes[1].set(
        xticks=range(5),
        xticklabels=["PD", "Teacher", "Action", "Response", "Guarded"],
        ylabel="Pushed-case success",
        ylim=(0, 1.05),
        title="Frozen stronger-push test",
    )
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    fig.savefig(args.output / "results.svg")
    plt.close(fig)
    (args.output / "README.md").write_text(
        f"""# Response-Orthogonal Residual Consolidation

{lead}

A research prototype for separating simple control from a neural residual **by closed-loop behavior**, followed by an explicit decision about whether the network can be removed. It is an offline analysis and consolidation mechanism for an existing PPO actor; no new PPO policy was trained.

## Mechanism and candidate novelty

Action-space orthogonality can leave behaviorally redundant corrections: for `y = 5u1 + u2`, neural action `(0,1)` and simple action `(0.2,0)` have identical response. We probe closed-loop policy directions, fit the response of an interpretable controller family to the neural direction, and transfer the fitted part while preserving the full composed action.

The candidate distinction is **closed-loop response-space division of labor + action-preserving transfer + model-wise nonlinear pruning checks**. Projection algebra, distillation and Taylor bounds are established tools. This implementation does not establish priority or a paper-level novelty claim. Closest work and derivations are in the [method note](../../docs/RESPONSE_ORTHOGONAL.md).

## Implementation, test, improvement

1. Implemented weighted response projection, rank diagnostics, a local unexplained-response fraction and a composition-preserving split.
2. Tested an exported residual actor using paired Genesis rollouts in nominal explicit PD and delayed / speed-limited PD. Cold-reset response repeatability was checked before fitting. Four simple directions capture pitch offsets and feedback.
3. Improved the local rule with full nonlinear calibration: examine scales 0.25/0.5/1 of the response fit, require squared relative response error at most 0.1 **in every calibration model**, and require task-quality bounds. Select by worst-model error; retain the complete teacher if none qualify.
4. Freeze the decision and controllers before a fresh test bank. MuJoCo is not used for fitting or selection.

## Local response matching

Calibration seed 17400 and independent-case validation seed 17401 each contain eight cases, 30 N / 0.12 s pulses and a 2 s horizon. Values are normalized trajectory errors relative to the full teacher, not recovery-success rates.

| Genesis actuator configuration | Action fit RMSE | Response fit RMSE |
|---|---:|---:|
{chr(10).join(local_lines)}

{comparison}. This local comparison alone does not establish a control-performance benefit.

Numerical response rank: {local["rank"]}; local unexplained response fraction: {local["calibration_unexplained_response_fraction"]:.4f}. A small fraction is local to the measured controller family and horizon. The four-direction family here differs from the earlier full-joint constant / linear surrogates, so its unexplained fraction must not be compared directly with the earlier constant-action amplitude fraction.

{integrity_text}
## Frozen recovery test

New seed 17502; 16 pushed cases (60/90 N) and eight quiet cases; 4 s horizon. Both the initial-state distribution realization and push strength differ from calibration. The existing benchmark's complete-episode, tilt/displacement and recovery criteria are used.

| Engine | Original PD | Neural teacher | Action fit | Response fit | Guarded consolidation |
|---|---:|---:|---:|---:|---:|
{chr(10).join(test_lines)}

Calibration decision: {action}

The actor and frozen selection hashes were checked after testing. This is **one existing training seed**, so no multi-seed learning-efficiency or superiority claim follows. Response imitation error and recovery success are different outcomes. MuJoCo also changes the engine, so this experiment does not isolate engine shift from disturbance shift. Fallback retaining a teacher preserves its behavior but is not evidence of successful compression or better control.

![Measured outcomes](results.svg)

Interaction cost: {short_cases} short-assay scenarios plus {sum(len(run["episodes"]) for run in rows.values())} full benchmark episodes ({full_steps} benchmark control steps). Probing is not treated as free training data.

## Reproduce and inspect

The refinement output includes `selected_controller/`: an unchanged teacher export when pruning is rejected, or a simple control descriptor when accepted. Install the `sim2sim` extra for MuJoCo replay.

```bash
ghrl response_study --actor <export>/policy.pt --output outputs/response_local
ghrl response_refine --study outputs/response_local --bundle <export> \\
  --output outputs/response_refined
ghrl response_integrity --study outputs/response_local --actor <export>/policy.pt \\
  --output outputs/response_integrity
ghrl response_report --study outputs/response_local \\
  --refinement outputs/response_refined --integrity outputs/response_integrity \\
  --output outputs/response_report
```

[Structured results](summary.json) · [Per-case evidence](episodes.json) · [Calibration-only selection](selection.json) · [Frozen test bank](test_bank.json) · [Method and proofs](../../docs/RESPONSE_ORTHOGONAL.md)
""",
        encoding="utf-8",
    )
    test_line = "测试记录请查对应运行产物。"
    if args.test_log:
        matches = re.findall(r"(\d+) passed", args.test_log.read_text())
        if not matches:
            raise ValueError("No successful test summary found")
        test_line = f"{matches[-1]}项测试通过。"
        write_json(
            args.output / "checks.json",
            {"passed": int(matches[-1]), "test_log_sha256": sha256(args.test_log)},
        )
    change_text = "；".join(
        f"{model}的响应RMSE变化为{-delta:+.2f}%" for model, delta in relative_changes.items()
    )
    integrity_zh = ""
    if integrity:
        integrity_zh = (
            "执行一致性改进："
            + "；".join(
                f"{model}的重放最大误差从{value['naive_max_response_error']:.6g}降为{value['canonical_max_response_error']:.6g}"
                for model, value in integrity.items()
            )
            + "。"
        )
    decision_zh = (
        "没有候选满足预设条件，因此保留网络。"
        if not decision["prune"]
        else f"校准选择了{decision['selected']}用于删网，实际效果见下表。"
    )
    effect_zh = "；".join(
        f"{engine}中，改进决策相对直接响应拟合删网的恢复率变化为{100 * (values['guarded']['success_rate'] - values['response']['success_rate']):+.2f}个百分点"
        for engine, values in refined["results"].items()
    )
    zh_rows = "\n".join(
        "| "
        + " | ".join(
            [
                engine,
                *[
                    f"{values[name]['success_rate'] * 100:.2f}%"
                    for name in ("teacher", "response", "guarded")
                ],
            ]
        )
        + " |"
        for engine, values in refined["results"].items()
    )
    (args.output / "REPORT_ZH.md").write_text(
        f"""# 闭环响应正交残差：实现、测试与改进

**结论：已完成研究原型和跨引擎测试。当前效果是避免不可靠的删网，尚未证明控制性能突破或成功压缩。**

**核心想法。** 用机器人闭环行为判断控制器分工：简单反馈能复现的响应转交给简单控制器，剩余部分留给网络。与仅拟合动作数值相比，它考虑了动力学如何放大、削弱或抵消动作作用。

**创新候选。** 闭环响应空间分解、保持原总动作的分量吸收、逐模型非线性删网检查组成一个可执行机制。正交投影、蒸馏和局部泰勒界本身已有研究，不能据此宣称世界首创。相近工作与推导见[方法说明](../../docs/RESPONSE_ORTHOGONAL.md)。

**实现与改进。** 已实现投影核心、真实动力学探测、冻结测试和选定控制器导出。首轮独立案例中，{change_text}。改进采用完整非线性校准；{decision_zh}{integrity_zh}

**冻结测试结果。** 每个方法16个推扰案例、8个安静案例，4秒时域；MuJoCo未参与拟合或选型。

| 引擎 | 原神经策略 | 直接响应拟合后删网 | 改进后的决策 |
|---|---:|---:|---:|
{zh_rows}

{effect_zh}。若保留网络，其效果来自执行原策略，不能解释成优于原策略。此次只分析一个已有训练种子，没有训练新的PPO，也没有真机验证；不能推断学习效率或统计显著性。

{test_line}完整逐案例结果、原始响应、配置和源码快照均保留。该原型适合继续验证“何时能简化学习控制器”，尚不宜包装成已验证的性能提升算法。

[英文报告与复现命令](README.md) · [结构化结果](summary.json) · [逐案例证据](episodes.json)
""",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "decision": decision,
                "local_validation": local["validation"],
                "test_success": {
                    e: {m: v["success_rate"] for m, v in d.items()}
                    for e, d in refined["results"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
