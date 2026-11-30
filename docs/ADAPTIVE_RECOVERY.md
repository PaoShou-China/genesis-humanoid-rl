# Retained recovery mechanisms

The executed controller uses a fixed PD base and, when explicitly enabled, a bounded residual. Smooth residual gating has been removed from the action pipeline and configuration schema. Old gate-bearing configurations fail validation instead of silently changing behavior.

## What is retained

| Mechanism | Role | Evidence and scope |
| --- | --- | --- |
| Calibrated PD | Default recovery reference | Stable quiet cases and frozen-case recovery measurements; no hardware claim |
| Fixed-budget residual RL | Optional learning interface around PD | Zero actor initialization, explicit 0.05 rad correction budget and shared training/deployment composition; recovery improvement has not been established |
| Minimal reward | Task target plus failure event | Prior three-seed development comparison selected the simplest tied reward; effort and slew costs are zero in the new recovery presets |
| Actuator dynamics and limits | Execute the same declared physical constraints | Explicit sampled PD, delay, effort limits and available BAM-inspired models; illustrative BAM parameters remain uncalibrated |
| Frozen cases and independent engine replay | Compare controllers under explicit initial states and force pulses | Full first-episode outcomes, quiet/pushed results, exposure and recovery checks, exact case hashes |
| Recovery witnesses and history checks | Offline diagnostic tools | Successful witness replays establish a tested recovery option; unsupported histories and failed searches remain unknown |

The executed action is simply

$$q_{\mathrm{target}}=q_{\mathrm{base}}+\operatorname{clip}(a,-1,1)b,$$

with fixed residual cap `b`. Hardware effort, position and speed constraints retain their existing execution paths. There is no state-dependent multiplier on the residual.

## Ready-to-use configurations

- `configs/tasks/h3_recovery_pd.yaml`: calibrated PD, disabled residual, target plus failure reward, explicit actuator timing and near-boundary push distribution.
- `configs/tasks/h3_recovery_residual.yaml`: identical physics and objective, with the 0.05 rad residual enabled. Use the existing residual PPO preset for zero deterministic actor output and small exploration.
- `configs/tasks/h3_recovery_feedback.yaml`: optional frozen ankle/hip feedback around PD, with no learned residual. The four-second regression check recovered one extra pushed case in each engine; this does not establish broad superiority.
- `configs/tasks/h3_recovery_feedback_residual.yaml`: the same frozen feedback with a fresh residual actor. `action_scale=0.05` and the existing normalized action clip keep the combined feedback-plus-residual target within 0.05 rad of home; no larger action budget is used to obtain the comparison.

```bash
# Frozen four-second controller and cross-engine regression check.
ghrl retained_recovery --output outputs/retained_recovery

# Explicitly opt into residual training; this does not assert a performance gain.
ghrl train --task H3 --task-config configs/tasks/h3_recovery_residual.yaml \
  --method residual --num-envs 8 --device cpu --iterations 300 \
  --output outputs/recovery_training
```

The regression check compares PD with the nonzero feedback law previously selected on another development bank. It freezes coefficients before replay and performs no new search or training. A favorable small-bank result does not promote that law to the default. [Measured outcomes](../reports/retained_recovery/README.md) retain the exact cases and per-episode results.

The feedback uses `[1, gravity_x, gravity_y, angular_velocity_x, angular_velocity_y]` with fixed per-joint coefficients. The sparse configuration is interpreted by the same Genesis and MuJoCo control path. Tests compare physical joint-target offsets against the original frozen-law replay on 1,000 random states, including saturation. Hardware gains and limits are unchanged. Train a fresh actor with the feedback-residual profile: its normalized last-action observations differ from the original profile.

## Diagnostics remain optional

`ghrl adaptive_recovery` remains a development study for witness search, causal history prediction, finite-family hypothesis checks and optional evidence-conditioned PPO sampling. It no longer constructs or evaluates a gate. It does not deploy model updates or automatically expand residual limits. Any larger-cap evaluation is a counterfactual diagnostic trial with unchanged motor constraints.

History features contain only current/past state, applied target offsets and simulator-known external force. Terminal-to-reset transitions are excluded. Excitation, sample count and empirical support checks can force abstention. One compatible model and mismatching alternatives provide conditional candidate-family evidence; overlapping candidates do not identify a physical change. Empirical calibration is not a universal identification certificate.

Successful same-state, same-physics, same-cap recovery replays can establish a policy gap. Search failure does not establish impossibility. A successful expanded-cap trial does not prove the original cap insufficient. The evidence-conditioned sampler retains support for unknown cases and remains unchanged when no witnessed policy gaps exist.

Paired intervention comparisons retain costs and uncertainty. The small structured banks do not satisfy the independence assumptions needed for automatic statistical selection. These diagnostics are engineering checks, not demonstrated control-performance improvements.

## Removed or not promoted

The [archived experiment](../reports/adaptive_recovery/README.md) used two-second debugging episodes, eight pushed cases and four quiet cases per controller. The tested gate reduced nonzero-feedback recovery from 62.5% to 50% in both engines. It is removed from executable control code; archived configurations and negative results remain as evidence. The original reproducer is available in git commit `75316e7`.

The same study found no new recovery witnesses that changed sampling weights, and the refreshed history predictor had slightly higher independent prediction error. Automatic model refresh and adaptive sampling are therefore not part of the default controller or training preset. The original TILT, DSSDL, MA-APG and SAC-CLF algorithms are not claimed to be reproduced by these diagnostic baselines.
