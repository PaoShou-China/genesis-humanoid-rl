<div align="center">

# Genesis Humanoid RL

**A unified control and reinforcement learning benchmark for Unitree G1**

Genesis · GenesisLab · RSL-RL PPO · MuJoCo

[Quick start](#quick-start) · [Task suite](#task-suite) · [Control & dynamics](#control--dynamics) · [Experiments](#experiments) · [Documentation](#documentation)

</div>

![Framework: task definitions configure PPO, shared control and Genesis simulation; frozen cases support evaluation and MuJoCo replay.](docs/assets/framework.svg)

Train policies, compose them with control priors, and evaluate them under replayable physical conditions. One shared control path connects training, evaluation, and supported cross-engine deployment.

| Tasks | Control | Dynamics | Evaluation |
| :--- | :--- | :--- | :--- |
| 14 environments on a floating-base, 29-DoF G1 | PPO, bounded residual RL, PD references and target shielding | Implicit / explicit PD, actuator delay, BAM-inspired drive and friction models | Frozen initial states and force pulses, full-episode metrics and independent MuJoCo replay |

**Research status:** [Contributions, measured utility, and remaining evidence gaps](docs/RESEARCH_STATUS.md). Fixed feedback has a small cross-engine recovery benefit; response-space consolidation remains a research prototype; PPO value initialization has no demonstrated recovery gain.

## Framework

- **Define the experiment.** Task configurations specify commands, objectives, resets, rewards and physical conditions independently of the learning method.
- **Share the controller.** Training and evaluation use the same action composition, actuator limits and optional target projection. Supported exports retain a portable control contract.
- **Model the execution path.** Configure actuator timing, electrical limits, friction, contact settings and proprioceptive delay or observation history.
- **Measure the outcome.** Keep first-episode terminal states, actual push exposure, recovery times, independent training seeds and traceable run artifacts.

The project provides executable environments and research infrastructure. Task availability does not imply a converged policy. BAM parameters supplied here are illustrative and require identification; cross-engine evaluation does not establish hardware transfer.

## Quick start

Use an isolated Python environment and follow the [installation guide](docs/INSTALLATION.md) for the tested dependency stack and robot asset setup. From an installed environment:

```bash
ghrl doctor
ghrl assets --output outputs/assets.json
ghrl tasks
```

**Evaluate the calibrated standing controller**

```bash
ghrl evaluate --task H1 --task-config configs/tasks/h1_stiff_pd.yaml \
  --agent zero --episodes 8 --num-envs 2 --seed 201 --device cpu \
  --video --output outputs/standing
```

`zero` means zero policy correction around the active PD controller. Motor torque limits remain unchanged.

**Check the PPO training pipeline**

```bash
ghrl train --task H2 --num-envs 2 --device cpu \
  --ppo-config configs/algorithms/ppo_smoke.yaml --output outputs/ppo_check
```

This short run checks updates and checkpoint serialization. Evaluate a trained checkpoint independently:

```bash
ghrl evaluate --task H2 --checkpoint outputs/ppo_check/model_final.pt \
  --evaluation-config configs/evaluation/nominal.yaml \
  --episodes 8 --num-envs 2 --device cpu --output outputs/policy_eval
```

Use a new output directory for each run. `python -m humanoid` is equivalent to `ghrl`; use `ghrl <command> --help` for arguments.

## Task suite

Task definitions share the same environment interface, while objectives, observations and success criteria remain explicit.

| Area | IDs | Environments |
| :--- | :--- | :--- |
| Balance & recovery | H1, H3 | Standing balance; physical push recovery |
| Locomotion & terrain | H2, H4, H12, H13 | Velocity tracking; rough terrain; stairs; slopes |
| Navigation | H6, H7 | Heading control; waypoint reaching |
| Motion & posture | H5, H8, H10, H11 | Reference joint-motion tracking; crouch / height tracking; prone / supine recovery; jumping and landing |
| Interaction | H9, H14 | Bimanual reaching; contact-based object pushing |

[Task specifications](docs/TASK_SUITE.md) define each MDP, data dependency and success criterion. H5 requires a real, named NPZ motion file. Reaching and rigid-body pushing do not provide articulated grasping or carrying. Goal-conditioned observations are not yet supported by the portable MuJoCo adapter.

## Control & dynamics

### Control priors and residual learning

A fixed controller supplies the base target; PPO learns a bounded joint-position correction:

$$
q_{\mathrm{ref}} = q_{\mathrm{base}} + \Delta q_{\theta},
\qquad |\Delta q_{\theta,j}| \leq 0.05\;\mathrm{rad}.
$$

Residual actors start with zero deterministic output and small exploration. The base controller stays fixed, and evaluation can disable the learned correction under the same physical conditions. [Residual RL guide →](docs/RESIDUAL_RL.md)

**Response-aware consolidation — research prototype.** A local response-space decomposition asks which learned corrections can be reproduced by a simple feedback family. Nonlinear calibration guards pruning, and canonical execution preserves the complete policy while its neural branch is retained. Current tests do not establish a recovery-performance gain. [Method and derivations](docs/RESPONSE_ORTHOGONAL.md) · [Short experimental report](reports/response_orthogonal/README.md)

**Recovery diagnostics.** Replay-confirmed recovery witnesses, history-prediction checks and cost-aware trial comparisons support offline diagnosis. Unsupported failures remain unknown. These tools do not automatically change the controller, model or training distribution. The tested smooth gate was removed after degrading recovery in both engines. [Retained mechanisms and evidence](docs/ADAPTIVE_RECOVERY.md)

| Method | Configuration / entry point |
| :--- | :--- |
| Nominal PPO | `configs/tasks/h2_velocity.yaml` |
| PPO with domain randomization | `configs/tasks/h2_domain_randomized.yaml` |
| Bounded residual RL | `configs/tasks/h1_residual_rl.yaml`, `h3_residual_rl.yaml` |
| Calibrated standing / recovery PD | `configs/tasks/h1_stiff_pd.yaml`, `h3_stiff_pd.yaml` |
| Recovery PD with the selected minimal reward | `configs/tasks/h3_recovery_pd.yaml` |
| Fixed-budget residual training with the same objective | `configs/tasks/h3_recovery_residual.yaml` |
| Optional frozen ankle / hip feedback | `configs/tasks/h3_recovery_feedback.yaml` |
| Residual RL around the frozen feedback | `configs/tasks/h3_recovery_feedback_residual.yaml` |
| Soft joint-limit penalties | `configs/tasks/h2_soft_safety.yaml` |
| PD target projection | `configs/tasks/h2_shield.yaml` |

Target projection reports infeasible intervals and interventions. It constrains joint targets and a nominal PD torque proxy; it provides no formal fall-prevention guarantee.

### Actuator and observation models

| Component | Implemented mechanism |
| :--- | :--- |
| Actuation | Implicit PD or explicit sampled PD; effort limits; physics-step command delay; optional speed envelope |
| BAM-inspired dynamics | Electrical current and back-EMF constraints, shared supply, solver-enforced static / dynamic friction budget |
| Sensing | Proprioceptive delay and term-wise observation history; optional actor profile without linear-velocity truth |
| Contact & variation | Configurable flat-ground contact settings; friction, torso mass and PD randomization |
| Rewards | Task target, normalized effort / slew costs and a one-shot failure event; component diagnostics and cost ablations |

[Modeling and rewards](docs/FIDELITY_AND_REWARDS.md) distinguish implemented equations from identified fidelity. Sensor-history exports and complex-terrain contact overrides have explicit adapter limits. Full state estimation and calibrated hardware models remain open work.

## Experiments

### Reproduce the recovery study

```bash
# Three rewards × three seeds; 19,200 transitions per training run.
ghrl recovery_study --output outputs/recovery \
  --iterations 300 --seeds 0 1 2

ghrl recovery_report outputs/recovery --output outputs/recovery_report
```

The study calibrates the strong PD reference, trains near its measured recovery boundary, tests model sensitivity, ablates reward costs, compares simple controller surrogates, and freezes selections before Genesis / MuJoCo testing. Initial joint states, root states and physical force pulses are replayed explicitly. [Protocol →](docs/RECOVERY_STUDY.md)

### Measured recovery results

Frozen test: **16 pushed cases and 8 quiet cases per policy**. Success rates below include pushed cases only. Residual results aggregate three independently trained seeds.

| Engine | Original PD | Constant-offset control | Residual RL, mean ± seed SD |
| :--- | ---: | ---: | ---: |
| Genesis | 56.25% | 50.00% | 54.17% ± 3.61 pp |
| MuJoCo | 50.00% | 50.00% | 50.00% ± 0.00 pp |

Under this short CPU training budget, residual RL did not improve recovery success over the strong PD reference. Validation selected the simplest **task target + failure event** reward; adding costs did not improve success. The original PD remains the default. These are development measurements, not convergence or hardware-validation claims. [Full results and per-case evidence →](reports/recovery_v7/README.md)

### Scale and inspect

**Check retained recovery controllers**

```bash
ghrl retained_recovery --output outputs/retained_recovery

ghrl train --task H3 --task-config configs/tasks/h3_recovery_residual.yaml \
  --method residual --num-envs 8 --device cpu --iterations 300 \
  --output outputs/recovery_training
```

The check replays the original PD and a previously frozen feedback candidate on the existing four-second case bank in Genesis and MuJoCo. It performs no training or retuning. PD remains the default; fixed-budget residual PPO remains an optional training method. The reward uses task target and failure only. Additional adaptation tools are opt-in experiments. [Current workflow](docs/ADAPTIVE_RECOVERY.md) · [Archived rejected-gate evidence](reports/adaptive_recovery/README.md)

The frozen nonzero feedback recovered one additional pushed case in each engine on the 16-push / 8-quiet regression bank: Genesis **56.25% → 62.50%**, MuJoCo **50.00% → 56.25%**, with quiet success unchanged at 100%. It is available as an optional base controller and residual-training prior. These are fixed-feedback results, not a learned-policy gain. The combined feedback-plus-residual target remains within **0.05 rad** of the home pose. [Four-second evidence](reports/retained_recovery/README.md)

**PPO value initialization — optional experiment**

```bash
ghrl value_anchor_study --output outputs/value_anchor_pilot \
  --total-iterations 50 --warmup-iterations 25 --num-envs 4 --seeds 0
```

The study compares ordinary residual PPO with critic-only initialization using either the frozen initial stochastic policy or the base controller. All arms match training-transition and optimizer-step counts. Actor parameters stay unchanged during initialization; auxiliary trajectories never enter PPO's policy loss, and joint PPO starts from fresh data. Auxiliary timeout targets use actual pre-reset observations and a frozen initial critic for bootstrap. The short CPU check does not establish learning gains. [Method and constraints](docs/PPO_VALUE_ANCHOR.md) · [Execution report](reports/value_anchor/README.md)

```bash
ghrl sweep --task H2 --task-config configs/tasks/h2_domain_randomized.yaml \
  --seeds 0 1 2 3 4 --device cuda:0 --num-envs 4096 --output outputs/ensemble
```

The GPU command is a scaling example; GPU throughput and convergence are not established by the CPU study. Select budgets using independent evaluation.

| Workflow | Commands |
| :--- | :--- |
| Train and evaluate | `train` · `sweep` · `evaluate` |
| Inspect trajectories and videos | `plot` · `videos` · `compare` |
| Export and replay supported controllers | `export` · `sim2sim` |
| Check task and actuator execution | `task_smoke` · `fidelity_audit` |
| Plan and summarize transfer diagnostics | `transfer_plan` · `transfer_summary` |

Runs retain configurations, checkpoints, source snapshots, status and provenance. Evaluations retain episode tables, traces, command plans and hashes; additional objective / push plans are recorded where applicable. Statistics use independent training seeds, not repeated episodes as substitute seeds.

## Documentation

| Topic | Guides | Measured evidence |
| :--- | :--- | :--- |
| Setup & architecture | [Installation](docs/INSTALLATION.md) · [Architecture](docs/ARCHITECTURE.md) · [Dependency audit](docs/REFERENCE_PROJECTS.md) | [Standing calibration](reports/V2_PROGRESS.md) |
| Tasks & controllers | [Task suite](docs/TASK_SUITE.md) · [Methods](docs/METHODS.md) · [Residual RL](docs/RESIDUAL_RL.md) | [Task execution](reports/tasks_v5/README.md) · [Residual mechanism](reports/residual_v4/README.md) |
| Models & transfer | [Modeling / rewards](docs/FIDELITY_AND_REWARDS.md) · [Cross-engine evaluation](docs/SIM2SIM.md) | [Model checks](reports/fidelity_v6/README.md) · [Transfer checks](reports/transfer_v3/README.md) |
| Experimental practice | [Protocol](docs/EXPERIMENT_PROTOCOL.md) · [Metrics](docs/METRICS.md) · [Recovery study](docs/RECOVERY_STUDY.md) | [Recovery results](reports/recovery_v7/README.md) |
| Research priorities | [Research roadmap](docs/ROADMAP.md) | — |

## License

Original code is licensed under [Apache-2.0](LICENSE). Dependencies, robot assets and external policies retain their own licenses; see [NOTICE](NOTICE).
