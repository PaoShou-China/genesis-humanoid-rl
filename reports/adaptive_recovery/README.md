> Historical experiment: the adverse smooth gate has been removed from executable control code. Raw outcomes are retained. Current mechanisms are described in [the recovery guide](../../docs/ADAPTIVE_RECOVERY.md). The original reproducer is in git commit `75316e7`.

# Recovery adaptation: execution evidence

A CPU development check of diagnosis, evidence-conditioned training and smooth residual authority. This run uses a **2-second horizon**, 3 feedback candidates (including zero), one training seed, and 8 PPO iterations per sampler. It does not establish convergence, a recovery-performance advantage, causal dynamics identification, or formal stability.

| Heldout controller | Pushed success | Quiet success |
| --- | ---: | ---: |
| Genesis: evidence-weighted PPO | 50.00% | 100.00% |
| Genesis: PD reference | 50.00% | 100.00% |
| Genesis: uniform PPO | 50.00% | 100.00% |
| Genesis: nonzero feedback | 62.50% | 100.00% |
| Genesis: feedback + smooth gate | 50.00% | 100.00% |
| MuJoCo nonzero fixed | 62.50% | 100.00% |
| MuJoCo nonzero gate | 50.00% | 100.00% |

- Diagnostic signals: `{'policy_success': 10, 'unknown': 2}`; prediction statuses: `{'compatible': 12}`.
- Empirically separated dynamics hypotheses: **0 / 12**. Overlapping candidate predictions remain ambiguous.
- Independently reset witness replays match discovery outcomes: **True**.
- Evidence sampler differs from uniform: **False**.
- Changed-delay predictor MSE, with a common nominal normalization: **0.29608 → 0.297312**. Prediction improvement is not closed-loop improvement.
- Automatic intervention: **abstain**. The small structured bank does not meet the independence assumption for an intervention confidence certificate.
- Training transitions: **512**; recorded evaluation control transitions: **37,200**. Search and replay costs are included in `summary.json`.

An initial zero-feedback gate comparison was vacuous. The nonzero-feedback results use corrected development-only selection and separate physical replays; expanded-cap trials and diagnosis were updated consistently. Original records are retained. No method was promoted to the default. MuJoCo transition costs are not included in the Genesis total above.

Each heldout evaluation contains **8 pushed and 4 quiet cases**. The nonzero feedback is selected from a small feedback library, not learned by RL. A compatible prediction check does not establish unchanged dynamics: the tested two-physics-step delay change is only 4 ms. The tested smooth-gate configuration and refreshed predictor do not earn deployment from these results.

The history diagnostic uses simulator-known external force as context. It is not a hardware-ready identifier. Expanded-cap positive witnesses do not prove smaller-cap infeasibility. The smooth gate preserves the baseline only within its zero-authority region; no invariant G1 neighborhood has been proved. Original PD remains the default.

[Method](../../docs/ADAPTIVE_RECOVERY.md) · [Chinese report](REPORT_ZH.md) · [Per-case outcomes](episodes.json) · [Complete summary](summary.json)
