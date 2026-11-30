"""Interpretable standing feedback and explicitly limited PD-target projection."""

from dataclasses import dataclass

import torch


def ankle_feedback(gravity, angular_velocity, joint_names, spec, action_scale):
    """Correct root tilt with both ankles; an empirical controller, not a gait."""
    pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
    kp, kd = spec.get("kp", 0.5), spec.get("kd", 0.2)
    correction = torch.zeros(gravity.shape[0], len(joint_names), device=gravity.device)
    for side in ("left", "right"):
        correction[:, joint_names.index(f"{side}_ankle_pitch_joint")] = (
            kp * pitch + kd * angular_velocity[:, 1] + spec.get("ankle_bias_rad", 0.12)
        ).clamp(-0.4, 0.4)
        correction[:, joint_names.index(f"{side}_ankle_roll_joint")] = (
            kp * roll + kd * angular_velocity[:, 0]
        ).clamp(-0.2, 0.2)
        correction[:, joint_names.index(f"{side}_knee_joint")] = spec.get("knee_bias_rad", -0.1)
    return correction / action_scale


def linear_feedback(gravity, angular_velocity, joint_names, spec, action_scale):
    """Frozen sparse feedback with a fixed joint-target cap, without a gate."""
    features = torch.cat(
        [torch.ones_like(gravity[:, :1]), gravity[:, :2], angular_velocity[:, :2]], -1
    )
    matrix = gravity.new_zeros(5, len(joint_names))
    for name, coefficients in spec["coefficients_rad"].items():
        matrix[:, joint_names.index(name)] = gravity.new_tensor(coefficients)
    cap = spec["max_position_rad"]
    return ((features @ matrix) / cap).clamp(-1, 1) * (cap / action_scale)


@dataclass
class Projection:
    action: torch.Tensor
    intervention: torch.Tensor
    infeasible: torch.Tensor
    baseline_action: torch.Tensor | None = None
    residual_action: torch.Tensor | None = None
    effective_residual_action: torch.Tensor | None = None


def project_pd_target(action, *, q, dq, home, limits, kp, kd, effort, scale, clip) -> Projection:
    """Intersect target-position and affine-PD torque intervals where feasible.

    On an empty intersection, prioritize action/position targets and report it.
    This bounds a nominal PD proxy, not Genesis's implicit force or future states.
    """
    target = home + scale * action.clamp(-clip, clip)
    lower = torch.maximum(limits[..., 0], home - scale * clip)
    upper = torch.minimum(limits[..., 1], home + scale * clip)
    torque_low = q + (-effort + kd * dq) / kp
    torque_high = q + (effort + kd * dq) / kp
    feasible_low, feasible_high = (
        torch.maximum(lower, torque_low),
        torch.minimum(upper, torque_high),
    )
    empty = feasible_low > feasible_high
    projected = torch.minimum(torch.maximum(target, feasible_low), feasible_high)
    fallback = torch.minimum(torch.maximum(target, lower), upper)
    projected = torch.where(empty, fallback, projected)
    result = (projected - home) / scale
    return Projection(result, (result - action).abs().amax(-1) > 1e-6, empty.any(-1))


class ActionPipeline:
    """One action path for training, evaluation, residual feedback and shielding."""

    def __init__(self, env, spec):
        self.env, self.spec = env, spec
        self.robot = env.scene["robot"]
        entity, ids = self.robot.gs_entity, self.robot.indexing.joint_dofs_idx
        self.kp, self.kd = entity.get_dofs_kp(ids), entity.get_dofs_kv(ids)
        lower, upper = entity.get_dofs_force_range(ids)
        self.effort = torch.minimum(lower.abs(), upper.abs())

    def __call__(self, action):
        data = self.robot.data
        return process_action(
            action,
            spec=self.spec,
            q=data.joint_pos,
            dq=data.joint_vel,
            home=data.default_joint_pos,
            limits=data.joint_pos_limits,
            gravity=data.projected_gravity_b,
            angular_velocity=data.root_ang_vel_b,
            joint_names=self.robot.joint_names,
            kp=self.kp,
            kd=self.kd,
            effort=self.effort,
        )


def process_action(
    action, *, spec, q, dq, home, limits, gravity, angular_velocity, joint_names, kp, kd, effort
):
    """Shared Genesis/MuJoCo control composition; contains no simulator calls."""
    if not torch.isfinite(action).all():
        raise FloatingPointError("Policy produced a non-finite action")
    ctrl = spec.get("controller", {})
    residual = spec.get("residual")
    baseline = torch.zeros_like(action)
    if ctrl.get("type") == "ankle_feedback":
        baseline = ankle_feedback(
            gravity,
            angular_velocity,
            joint_names,
            ctrl,
            spec["action_scale"],
        )
        if residual is None:
            action = baseline + ctrl.get("residual_scale", 1.0) * action
    elif ctrl.get("type") == "linear_feedback":
        baseline = linear_feedback(
            gravity, angular_velocity, joint_names, ctrl, spec["action_scale"]
        )
        if residual is None:
            action = baseline + action
    if residual is not None:
        if "authority" in residual:
            raise ValueError("Residual authority gates were removed; use a fixed position budget")
        correction = action.clamp(-1, 1) * residual["max_position_rad"] / spec["action_scale"]
        if "joint_names" in residual:
            mask = action.new_tensor([name in residual["joint_names"] for name in joint_names])
            correction = correction * mask
        if not residual.get("enabled", True):
            correction = torch.zeros_like(correction)
        action = baseline + correction
    if not torch.isfinite(action).all():
        raise FloatingPointError("Policy produced a non-finite action")
    if spec.get("shield", {}).get("type") == "pd_target":
        result = project_pd_target(
            action,
            q=q,
            dq=dq,
            home=home,
            limits=limits,
            kp=kp,
            kd=kd,
            effort=effort,
            scale=spec["action_scale"],
            clip=spec["action_clip"],
        )
        if residual is not None:
            baseline = project_pd_target(
                baseline,
                q=q,
                dq=dq,
                home=home,
                limits=limits,
                kp=kp,
                kd=kd,
                effort=effort,
                scale=spec["action_scale"],
                clip=spec["action_clip"],
            ).action
    else:
        applied = action.clamp(-spec["action_clip"], spec["action_clip"])
        flags = torch.zeros(action.shape[0], dtype=torch.bool, device=action.device)
        result = Projection(applied, (applied - action).abs().amax(-1) > 1e-6, flags)
        baseline = baseline.clamp(-spec["action_clip"], spec["action_clip"])
    if residual is not None:
        result.baseline_action = baseline
        result.residual_action = correction
        result.effective_residual_action = result.action - baseline
    return result
