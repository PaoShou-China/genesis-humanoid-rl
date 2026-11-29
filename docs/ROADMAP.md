# Research priorities and acceptance criteria

The repository is one integrated benchmark. Progress is assessed by executable mechanisms and measured outcomes rather than numbered development stages.

## Working foundation

The platform provides H1–H14 task definitions, PPO training, bounded residual control, PD target projection, physical push disturbances, terrain tasks, domain randomization, actuator timing, BAM-inspired drive / friction dynamics and supported MuJoCo replay. Runs retain configurations, checkpoints and evidence.

The strong standing PD reference is calibrated. A short three-seed recovery study did not show residual RL improving success over that reference. Task smoke checks establish execution, not learned task proficiency. See the [recovery results](../reports/recovery_v7/README.md) and [task evidence](../reports/tasks_v5/README.md).

## Priorities

| Priority | Work | Acceptance evidence |
|---|---|---|
| Recovery capability | Diagnose action authority and recovery behavior near the strong-controller boundary | Full episodes, quiet stability, recovery times and held-out force / initial-state cases |
| Reliable locomotion | Establish converged velocity-tracking and terrain baselines | Independent success metrics, matched budgets and multiple training seeds |
| Model fidelity | Identify actuator parameters and calibrate contact / observation models | Measured identification data, held-out excitation and parameter uncertainty |
| Transfer robustness | Study sensitivity to engine, timing and gain changes using frozen contracts | Replayed states / commands, independent MuJoCo tests and no test-driven retuning |
| Broader methods | Add learning-based dynamics or full-body imitation when supporting data and baselines exist | Explicit data dependencies, executable baselines and isolated ablations |

## Experimental gates

1. Verify real floating-base simulation, robot assets and the original torque limits.
2. Establish a strong control reference before comparing learned corrections.
3. Check training, save / load, resume and independent evaluation separately from convergence.
4. Seal validation and test conditions; report all failures and independent seed variability.
5. Release complete method tables and run evidence before claiming algorithmic benefit.

The current project has no hardware validation, IMU state estimator or robot SDK runner. Independent inertia randomization, calibrated hardware models and full-body imitation remain open work. Cross-engine agreement alone is not a sim-to-real certificate.
