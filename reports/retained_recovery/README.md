# Retained recovery controllers

Fixed-controller regression check: **4 seconds**, **16 pushed + 8 quiet cases** per controller, frozen initial states and force pulses in both engines. Coefficients were fixed before replay. No new policy was trained or tuned on this bank.

| Engine | PD | Frozen feedback | Quiet: PD / feedback |
| --- | ---: | ---: | ---: |
| Genesis | 56.25% | 62.50% | 100.00% / 100.00% |
| MuJoCo | 50.00% | 56.25% | 100.00% / 100.00% |


The current execution path retains calibrated PD, optional fixed-budget residual RL, the selected target-plus-failure reward, physical actuator limits and explicit replay checks. The smooth gate was removed; automatic model updates and evidence-driven sampling are not defaults. The frozen feedback is available as an optional base controller and residual-training prior. PD remains the default recovery reference; these are not RL performance gains or broad superiority claims.

This bank differs in horizon, forces and initial states from the earlier two-second check. The comparison tests portability of that candidate; it does not isolate the causal effect of episode length or establish a statistical guarantee.

[Current workflow](../../docs/ADAPTIVE_RECOVERY.md) · [Chinese report](REPORT_ZH.md) · [Outcomes](episodes.json)

Additional execution check: 2 PPO updates, 64 transitions, checkpoint saved; no convergence or policy-performance claim.
