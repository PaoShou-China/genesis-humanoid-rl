# PPO value initialization: execution evidence

Three arms: ordinary residual PPO, value pretraining from the frozen initial stochastic policy, and value pretraining from the base controller. Each arm uses 1600 training transitions and 50 optimizer steps per seed. Actor-update counts and FLOPs differ by design. Seeds: [0]. The small CPU budget is an execution check, not a convergence experiment.

| Arm | Pushed success | Quiet success |
| --- | ---: | ---: |
| baseline_seed0 | 68.75% | 100.00% |
| initial_seed0 | 62.50% | 100.00% |
| base_seed0 | 68.75% | 100.00% |

| Value warmup arm | Validation MSE before | Validation MSE after |
| --- | ---: | ---: |
| initial_seed0 | 2.42042 | 1.59495 |
| base_seed0 | 2.5859 | 0.568786 |

Validation errors are relative to each arm's own fixed bootstrapped targets and cannot be compared as common-policy true value errors across arms. Continuing-task timeouts and collection cutoffs bootstrap from actual pre-reset observations using the frozen initial critic; these are not exact Monte Carlo labels. Whole environment slots form disjoint fitting/validation partitions.

Actor weights remain unchanged during pretraining. Its optimizer is separate from PPO; the PPO rollout buffer stays empty, and fresh trajectories are collected before actor updates. No model update, residual gate or LayerNorm was introduced. This is explicit critic initialization inspired by data anchoring, not a reproduction of DAWN's SAC procedure or a new algorithmic novelty claim.

[Method](../../docs/PPO_VALUE_ANCHOR.md) · [Chinese report](REPORT_ZH.md)

The pilot did not show a recovery-success gain from base-value initialization: baseline and base-data warmup both reached 68.75%; initial-policy-data warmup reached 62.50%. These are 16 pushed and 8 quiet cases from one training seed. Default training remains unchanged.
