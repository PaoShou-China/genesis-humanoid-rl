# Methods

Task definitions and physical test conditions are independent of the learning method. Every run stores its resolved configuration; the benchmark exposes one shared control path for training and evaluation.

## PPO

RSL-RL implements PPO with separate actor and critic MLPs. The nominal configuration uses 512/256/128 hidden layers, 24-step rollouts, 5 learning epochs, 4 minibatches, gamma 0.99, lambda 0.95, clipping 0.2, learning rate 1e-3 and entropy coefficient 0.005. The resolved `runner.json` is authoritative for each run.

The nominal action specifies a joint-position offset around the default pose. This parameterization alone does not constitute residual learning around an independently designed controller.

`ppo_smoke.yaml` uses smaller networks and a short training budget to check updates and serialization. Smoke runs are not evidence of policy convergence.

## Control priors

- **Calibrated PD:** fixed stiffness and damping scales with original effort limits. H1/H3 use the calibrated standing reference by default.
- **Residual RL:** a fixed controller supplies the base target; PPO learns a bounded position correction with zero deterministic initial output and small exploration. See [Residual RL](RESIDUAL_RL.md).
- **Simple recovery controls:** fixed gains, tilt-dependent gain schedules, constant position offsets and five-feature linear feedback provide interpretable study controls. Fits from a policy's validation outputs test compressibility, not independent classical optimality.

## Randomization and constraints

PPO with domain randomization varies friction, torso mass and PD gains. Soft joint-limit penalties and PD target projection are separate method choices. Projection records interventions and infeasible target / torque-proxy intersections; it does not establish a formal safety guarantee.

Actuator dynamics, sensor timing and physical protocols are specified separately. See [extensions](EXTENSIONS.md) and [modeling / rewards](FIDELITY_AND_REWARDS.md).

## Evaluation

Disable the learned correction to compare residual and base control under matched physical conditions. Aggregate uncertainty over independent training seeds. Select rewards and simple controls using validation cases, then freeze them before testing. The [recovery study](RECOVERY_STUDY.md) follows this process and retains negative results.

Model-based RL and full-body imitation policies remain research work; the motion-tracking task interface does not imply a trained imitation policy.
