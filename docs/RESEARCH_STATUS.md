# Research contributions and measured utility

The scientific question is: **which part of a residual policy is necessary for closed-loop recovery, and which part can a simple controller reproduce without losing recovery behavior?**

This is a research direction, not a claim of established originality or performance superiority. Residual learning itself predates this project: see [Residual Policy Learning](https://arxiv.org/abs/1812.06298) and [Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201). Novelty requires a broader related-work comparison and stronger experiments.

## What is useful today

| Mechanism | Measured utility | Current decision |
| --- | --- | --- |
| Frozen ankle/hip feedback | Genesis recovery 56.25% to 62.50%; MuJoCo 50.00% to 56.25%; quiet success stays 100% | Optional base controller; retain PD as default |
| Shared bounded residual composition | Training and replay use the same target correction; feedback plus residual stays within 0.05 rad | Retain as an optional learning interface; no demonstrated RL advantage |
| Frozen cases and independent engine replay | Exposes engine-dependent outcomes under declared initial states and force pulses | Retain as experimental infrastructure; not hardware evidence |
| Response-space consolidation | Nonlinear checks rejected unsafe-to-prune candidates; retaining the original network preserved its behavior | Retain offline research prototype; no demonstrated compression |
| PPO critic initialization from base data | Single-seed pilot tied ordinary PPO at 68.75%; initial-policy initialization reached 62.50% | Default off; no recovery gain established |

Feedback measurements use 16 pushed and 8 quiet cases per engine, four-second episodes, and previously frozen coefficients. A 6.25 percentage-point gain represents one extra successful pushed case. These results do not establish statistical significance or general superiority. The value-initialization pilot uses a separate bank and training protocol; its percentages must not be compared directly against the feedback experiment.

## Candidate methodological contribution

The implemented response-space method combines three operations:

1. Measure how candidate corrections affect local closed-loop responses, rather than fitting only action values.
2. Transfer the component represented by a simple feedback family while preserving the original total action when the neural branch remains active.
3. Test the simplified controller with nonlinear rollouts before deciding whether the neural branch can be removed.

The current experiment rejected every pruning candidate. Original and retained-network controllers both recovered 75.00% in each engine; direct fitting followed by removal recovered 68.75%. Keeping the original network explains the retained performance. This is useful rejection evidence, not a learned performance gain, certified safety, or successful compression.

The next decisive experiment must demonstrate a nontrivial reduction in neural computation with a preregistered recovery-loss tolerance, across independent trained seeds and unseen disturbances. Compare against action-space distillation and equally sized feedback families, include full calibration cost, and freeze all selections before the independent engine test. Failure to compress must remain a reported outcome. No controller gate is needed for this offline comparison.

## Evidence and reproduction

- [Response-space method](RESPONSE_ORTHOGONAL.md) and [executed report](../reports/response_orthogonal/README.md).
- [Retained mechanisms](ADAPTIVE_RECOVERY.md) and [four-second replay evidence](../reports/retained_recovery/README.md).
- [PPO value initialization](PPO_VALUE_ANCHOR.md) and [matched-budget pilot](../reports/value_anchor/README.md).
- The value-anchor implementation passed 140 tests; [check record](../reports/value_anchor/checks.json). Unit tests establish software properties, not physical recovery performance.

```bash
ghrl retained_recovery --output outputs/retained_recovery
ghrl value_anchor_study --output outputs/value_anchor_pilot \
  --total-iterations 50 --warmup-iterations 25 --num-envs 4 --seeds 0
```

Rejected smooth-gate experiments remain archived for traceability; gates are removed from executable controller configuration. No new control mechanism is promoted on the basis of these limited experiments.
