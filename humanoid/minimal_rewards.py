"""One task target, two normalized costs, one terminal failure event.

Weights are development defaults, not empirically optimal values. Raw terms
fail loudly on NaN rather than relying on upstream reward sanitization.
"""

import torch


def task_target(env):
    data = env.scene["robot"].data
    if hasattr(env, "task_objective"):
        objective = env.task_objective
        objective.update()
        error = objective.error()
        if objective.kind == "heading":
            return 0.5 * (1 + error.cos())
        if objective.kind in ("waypoint", "object_push"):
            scale = objective.options["distance_m"]
        elif objective.kind == "height":
            lo, hi = objective.options["height_range_m"]
            scale = max(hi - lo, 0.04)
        else:
            scale = objective.options.get("reward_width", 0.25)
        if objective.kind == "getup":
            height = data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
            target = objective.options["upright_height_m"]
            deficit = (target - height).clamp(min=0) / target
            tilt = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1))
            return torch.exp(-deficit.square() - (tilt / (torch.pi / 2)).square())
        reward = torch.exp(-(error / scale).square())
        if objective.kind == "jump":
            landing = env.episode_length_buf * env.step_dt >= 1.6
            contact = env.scene["feet_contact"].data.in_contact.any(-1)
            reward = reward * (~landing | (objective.airborne & contact)).float()
        return reward
    if env.benchmark_spec["task"] in ("H1", "H3"):
        tilt = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1))
        origin = data.default_root_state[:, :2] + env.scene.env_origins[:, :2]
        distance = (data.root_pos_w[:, :2] - origin).norm(dim=-1)
        limits = env.benchmark_spec["success"]
        error = (tilt / limits["max_tilt_rad"]).square() + (
            distance / limits["max_root_displacement_m"]
        ).square()
    else:
        command = env.command_manager.get_command("base_velocity")
        error = ((data.root_lin_vel_b[:, :2] - command[:, :2]) / 0.5).square().sum(-1)
        error += ((data.root_ang_vel_b[:, 2] - command[:, 2]) / 0.5).square()
    return torch.exp(-error)


def effort_cost(env):
    """Mean squared motor torque / rated torque; common across actuator types."""
    robot = env.scene["robot"]
    low, high = robot.gs_entity.get_dofs_force_range(robot.indexing.joint_dofs_idx)
    rated = torch.minimum(low.abs(), high.abs()).clamp(min=1e-6)
    return (robot.data.applied_torque / rated).square().mean(-1)


def slew_cost(env):
    """Mean target slew squared relative to 10rad/s (normalizer, not a hardware limit); uses actual processed target."""
    return (env.target_slew_rad_s / 10.0).square().mean(-1)


def failure_event(env):
    # The manager multiplies rates by dt. This division makes a one-shot -1
    # failure remain -1 at different policy periods; timeout is not failure.
    return env.termination_manager.terminated.float() / env.step_dt


def strict(func):
    def checked(env):
        value = func(env)
        if value.shape != (env.num_envs,) or not torch.isfinite(value).all():
            raise FloatingPointError(f"Invalid reward term {func.__name__}")
        return value

    checked.__name__ = func.__name__
    return checked


def terms():
    from genesislab.managers import RewardTermCfg

    return {
        name: RewardTermCfg(func=strict(func), weight=weight)
        for name, func, weight in (
            ("task_target", task_target, 1.0),
            ("effort_cost", effort_cost, -0.01),
            ("slew_cost", slew_cost, -0.002),
            ("failure_event", failure_event, -1.0),
        )
    }
