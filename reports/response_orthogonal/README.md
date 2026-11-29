# Response-Orthogonal Residual Consolidation

The nonlinear calibration gate retained the complete teacher; direct pruning reduced recovery success on this test bank.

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
| explicit_pd | 0.02896 | 0.02726 |
| delay_speed | 0.02776 | 0.02779 |

explicit_pd: +5.85% RMSE reduction; delay_speed: -0.13% RMSE reduction. This local comparison alone does not establish a control-performance benefit.

Numerical response rank: 4; local unexplained response fraction: 0.8427. A small fraction is local to the measured controller family and horizon. The four-direction family here differs from the earlier full-joint constant / linear surrogates, so its unexplained fraction must not be compared directly with the earlier constant-action amplitude fraction.

## Numerical execution improvement

In float32, adding and subtracting a transferred control component can alter the composed action and its trajectory. The improved executor retains the original total directly while the neural branch remains active. The following paired real-dynamics checks compare both paths; this fixes execution equivalence, not task performance.

| Configuration | Naive max response error | Canonical max response error |
|---|---:|---:|
| explicit_pd | 0.00127012 | 0 |
| delay_speed | 0.00174985 | 0 |

## Frozen recovery test

New seed 17502; 16 pushed cases (60/90 N) and eight quiet cases; 4 s horizon. Both the initial-state distribution realization and push strength differ from calibration. The existing benchmark's complete-episode, tilt/displacement and recovery criteria are used.

| Engine | Original PD | Neural teacher | Action fit | Response fit | Guarded consolidation |
|---|---:|---:|---:|---:|---:|
| Genesis | 75.00% | 75.00% | 68.75% | 68.75% | 75.00% |
| MuJoCo | 68.75% | 75.00% | 68.75% | 68.75% | 75.00% |

Calibration decision: **Retain the neural branch.** No candidate met the calibration gate; guarded results explicitly alias the unchanged teacher.

The actor and frozen selection hashes were checked after testing. This is **one existing training seed**, so no multi-seed learning-efficiency or superiority claim follows. Response imitation error and recovery success are different outcomes. MuJoCo also changes the engine, so this experiment does not isolate engine shift from disturbance shift. Fallback retaining a teacher preserves its behavior but is not evidence of successful compression or better control.

![Measured outcomes](results.svg)

Interaction cost: 400 short-assay scenarios plus 192 full benchmark episodes (35580 benchmark control steps). Probing is not treated as free training data.

## Reproduce and inspect

The refinement output includes `selected_controller/`: an unchanged teacher export when pruning is rejected, or a simple control descriptor when accepted. Install the `sim2sim` extra for MuJoCo replay.

```bash
ghrl response_study --actor <export>/policy.pt --output outputs/response_local
ghrl response_refine --study outputs/response_local --bundle <export> \
  --output outputs/response_refined
ghrl response_integrity --study outputs/response_local --actor <export>/policy.pt \
  --output outputs/response_integrity
ghrl response_report --study outputs/response_local \
  --refinement outputs/response_refined --integrity outputs/response_integrity \
  --output outputs/response_report
```

[Structured results](summary.json) · [Per-case evidence](episodes.json) · [Calibration-only selection](selection.json) · [Frozen test bank](test_bank.json) · [Method and proofs](../../docs/RESPONSE_ORTHOGONAL.md)
