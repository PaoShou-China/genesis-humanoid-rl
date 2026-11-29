# Architecture

The benchmark is a thin extension of GenesisLab. It reuses the upstream robot, scene, tensor environment and PPO runner, while sharing task-specific control and evaluation code across experiments.

![Framework](assets/framework.svg)

| Layer | Responsibility | Implementation |
|---|---|---|
| Experiment definition | Robot audit, task objectives, reward profiles, resets and physical conditions | `configs/`, `humanoid/config.py`, `humanoid/task_catalog.py` |
| Environment | H1–H14 factories, commands, observations, task objectives and terminal conditions | `humanoid/environments.py`, `humanoid/task_objectives.py` |
| Learning | RSL-RL PPO and the TensorDict environment interface | `algorithms/ppo.py`, `scripts/train.py` |
| Control composition | Base target, bounded learned correction, optional target projection and diagnostics | `humanoid/control.py`, `humanoid/runtime.py` |
| Dynamics | Genesis rigid-body simulation; implicit / explicit PD; BAM-inspired electrical and friction models | `humanoid/actuators.py`, `humanoid/bam.py`, `humanoid/transfer.py` |
| Independent evaluation | First full episodes, terminal-state metrics, frozen state / pulse replay and seed-level aggregation | `evaluation/`, `scripts/evaluate.py`, `scripts/recovery_study.py` |
| Portable replay | Supported observation and control contracts; explicit actuation in MuJoCo | `humanoid/deployment.py`, `scripts/export.py`, `scripts/sim2sim.py` |
| Evidence | Configurations, checkpoints, source snapshots, hashes, trajectories and real simulation videos | `humanoid/provenance.py`, `visualization/`, `scripts/plot.py` |

## Runtime boundaries

Environment reset returns `(observations, extras)`; step returns `(observations, reward, terminated, truncated, extras)`. Training uses automatic resets. Evaluation uses manual resets so terminal states are measured before an environment is reset; later episodes cannot contribute to a slot's assigned first episode.

The runtime wraps the public physics-step boundary to reapply external torso forces at every physics step. Actuator transport delay advances on the physics clock, while proprioceptive delay advances on the policy clock. Partial resets isolate the affected environment's histories.

## Control and deployment

Policies parameterize joint-position targets. In residual mode, a fixed controller supplies the base target and the actor supplies a bounded correction in radians. Explicit sampled PD and BAM-inspired modes convert the composed target to limited motor effort; implicit PD delegates its integration to Genesis.

The portable adapter shares action composition and actuator equations with the Genesis path. It is a supported-contract adapter, not a universal simulator replacement. Goal-conditioned observations, sensor-history buffers and other unsupported contracts are rejected explicitly at export or replay.

## Provenance

The robot YAML is an audit record. The pinned GenesisLab asset defines the actual morphology and joint mapping; runs save the loaded mapping and asset hashes. Physical protocols are distinct from method choices, allowing residual on/off comparisons under the same physical conditions. Frozen recovery banks store initial joint and root states and pulse schedules explicitly.

A shared schema does not make contact solvers identical. BAM parameters require identification, and portable observations do not replace a hardware state estimator. See [modeling](FIDELITY_AND_REWARDS.md) and [cross-engine evaluation](SIM2SIM.md) for the boundaries.
