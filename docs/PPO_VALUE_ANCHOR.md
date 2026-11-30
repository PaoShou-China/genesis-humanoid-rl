# Base-policy value initialization for residual PPO

This is an opt-in experiment. Default training is unchanged. It transfers the idea of grounding early value predictions in base-policy experience; it does not reproduce DAWN's implicit replay-buffer warmup or establish a new algorithmic contribution.

## Mechanism

1. Create the ordinary residual PPO actor and critic. Hold the actor at its initial weights, including its nonzero exploration standard deviation.
2. Collect either **base-controller** trajectories (zero learned correction) or **initial stochastic-policy** trajectories. Store critic observations, rewards, termination flags and bootstrap values. There are no policy likelihoods in this dataset.
3. Fit the state-value critic to fixed discounted return targets using a separate Adam optimizer. All episodes in a simulator slot stay in the same training or validation partition. The actor and PPO optimizer are untouched.
4. Reset and start ordinary PPO with fresh trajectories. Its rollout storage contains none of the pretraining data. No persistent penalty forces the improving critic back to base-policy values.

This is **explicit critic initialization**, not implicit warmup. A zero-mean stochastic residual is not identical to the base controller. The initial-policy-data control tests whether any benefit comes specifically from base data rather than extra value fitting.

No LayerNorm, residual gate, reward modification or automatic model update is added.

## Correct return boundaries

Auxiliary collection temporarily disables auto-reset. The actual next observation is evaluated **before** resetting finished slots. Natural failures have zero continuation. For continuing tasks, time limits and collection cutoffs bootstrap from the frozen initial critic at the actual next state. Finite-horizon time limits use zero continuation. Return recursion never crosses resets; natural failure takes precedence over a simultaneous timeout.

These targets are **bootstrapped estimates**, not exact Monte Carlo values at continuing-task cutoffs. Their quality depends on the initial critic and truncation horizon.

The boundary handling above applies to auxiliary collection. Subsequent joint PPO delegates to the unchanged upstream runner, including its existing timeout-bootstrap convention; this work does not replace that implementation.

Support is currently restricted to separate feedforward actor/critic models, at least two environments, no RND/symmetry, no sensor delay/history profiles, and no changing push curriculum. Restrictions fail explicitly. Auto-reset settings and the curriculum counter are restored even on collection failure. The actor normalizer is not updated during collection.

## Three-arm study

```bash
# Bounded CPU check: one seed, 1,600 training transitions per arm.
ghrl value_anchor_study --output outputs/value_anchor_pilot \
  --total-iterations 50 --warmup-iterations 25 --num-envs 4 --seeds 0

# Larger development budget; adequacy requires checking learning curves.
ghrl value_anchor_study --output outputs/value_anchor_development \
  --total-iterations 300 --warmup-iterations 25 --num-envs 8 --seeds 0 1 2
```

The study uses the existing frozen-feedback residual controller and target-plus-failure reward. It disables the push curriculum for every arm. Initial model hashes must match across arms, and all start joint PPO from the same reset seed.

| Arm | Auxiliary phase | Joint PPO |
| --- | --- | --- |
| Baseline | None | Full budget |
| Initial policy | Collect from frozen initial stochastic actor; fit critic only | Subtract auxiliary collection budget |
| Base policy | Collect with zero learned residual; fit critic only | Subtract auxiliary collection budget |

Total environment transitions and optimizer-step counts match. Actor-update counts and FLOPs intentionally differ: some joint updates are replaced with critic-only initialization. Wall times and phase-specific costs are recorded. Validation data are included in the collection cost.

All policies are trained and exported before final evaluation on another seed's frozen states/pushes. No winner or hyperparameter is selected on evaluation results. A one-seed short run checks execution, not convergence or robustness.

## Direct training interface

`ghrl train` accepts:

- `--critic-warmup base` or `--critic-warmup initial`;
- `--warmup-steps`: auxiliary vector steps, not transition count;
- `--warmup-updates`, `--warmup-batch-size`, `--warmup-seed`;
- `--training-reset-seed`: a fresh reset for joint PPO.

The task must disable its push curriculum. Warmup cannot be combined with checkpoint resume; unused warmup budgets are rejected. `--iterations` still counts **joint PPO iterations**. The study command subtracts warmup from the total comparison budget.

## Evidence and interpretation

Each warmup run saves `value_anchor_data.pt`, boundary flags, fixed bootstrap values, slot-level split, before/after fitting losses, model hashes and optimizer/storage checks. PPO does not inherit auxiliary optimizer state.

A lower heldout fitting error concerns the **arm's fixed targets**, not true current-policy values. Targets and behavior distributions differ across arms; their fitting MSEs are not directly comparable as common-policy value errors. A useful method must improve independent learning/evaluation outcomes after including auxiliary costs.

[Execution report](../reports/value_anchor/README.md) records the bounded pilot and its limits.
