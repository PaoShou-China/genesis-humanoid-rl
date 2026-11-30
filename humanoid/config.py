"""Strict configuration loading, shared across training and evaluation."""

from pathlib import Path
from typing import Any
import math

import yaml

from humanoid.task_catalog import TASKS, CUSTOM_TASKS

ROOT = Path(__file__).resolve().parents[1]


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML mapping without evaluating custom YAML objects."""
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def task_config(task: str, path: str | Path | None = None) -> dict[str, Any]:
    """Resolve an implemented task, rejecting unverified robot variants."""
    if task not in TASKS:
        raise ValueError(f"Task {task} is not implemented; available: {list(TASKS)}")
    cfg = read_yaml(path or ROOT / "configs" / "tasks" / f"{TASKS[task]}.yaml")
    return validate_task(cfg, task)


def validate_task(cfg: dict[str, Any], task: str | None = None) -> dict[str, Any]:
    """Validate saved and supplied task configs through the same strict boundary."""
    task = task or cfg.get("task")
    if task not in TASKS:
        raise ValueError(f"Task {task} is not implemented")
    allowed = {
        "task",
        "robot",
        "episode_length_s",
        "action_scale",
        "action_clip",
        "commands",
        "rewards",
        "success",
        "reset_joint_range",
        "observation_noise",
        "randomization",
        "controller",
        "shield",
        "push",
        "push_distribution",
        "terrain",
        "reward_profile",
        "pd_gains",
        "actuator",
        "timing",
        "actor_observation",
        "residual",
        "objective",
        "contact",
        "sensing",
    }
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"Unknown task fields: {sorted(unknown)}")
    if cfg["task"] != task or cfg["robot"] != "g1_29dof":
        raise ValueError("Task identity mismatch or unverified robot asset")
    for key in ("episode_length_s", "action_scale", "action_clip"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if set(cfg["commands"]) != {"lin_vel_x", "lin_vel_y", "ang_vel_z"}:
        raise ValueError("Exactly three velocity command ranges are required")
    if task in ("H1", "H3") and any(list(pair) != [0.0, 0.0] for pair in cfg["commands"].values()):
        raise ValueError("Standing and standing push recovery require zero velocity commands")
    for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        lo, hi = cfg["commands"][key]
        if not all(math.isfinite(x) for x in (lo, hi)) or lo > hi:
            raise ValueError(f"Reversed command range: {key}")
    if any(not math.isfinite(value) for value in cfg["rewards"].values()):
        raise ValueError("Reward weights must be finite")
    expected_success = (
        {"tolerance", "hold_s"}
        if task in CUSTOM_TASKS
        else (
            {"max_tilt_rad", "max_root_displacement_m"}
            if task in ("H1", "H3")
            else {"max_mean_linear_error_m_s", "max_mean_yaw_error_rad_s"}
        )
    )
    if task in ("H12", "H13"):
        expected_success |= {"min_travel_m"}
    if set(cfg["success"]) != expected_success or any(
        not math.isfinite(value) or value <= 0 for value in cfg["success"].values()
    ):
        raise ValueError("Success thresholds must be positive and match the task")
    objective = cfg.get("objective", {})
    if task in CUSTOM_TASKS:
        if objective.get("type") != CUSTOM_TASKS[task]:
            raise ValueError("Objective type must match task identity")
        required = {
            "motion": {"motion_file"},
            "heading": {"heading_range_rad"},
            "waypoint": {"distance_m"},
            "height": {"height_range_m"},
            "reach": {"target_offset_m"},
            "getup": {"upright_height_m"},
            "jump": {"apex_height_m", "minimum_flight_height_m"},
            "object_push": {"distance_m"},
        }[objective["type"]]
        if set(objective) - required - {"type", "reward_width"} or required - set(objective):
            raise ValueError("Missing or unknown objective parameters")
        for name, value in objective.items():
            if name == "type":
                continue
            if name == "motion_file":
                if not isinstance(value, str) or not value:
                    raise ValueError("motion_file must be a path string")
            elif name in ("height_range_m", "heading_range_rad"):
                if (
                    not isinstance(value, (list, tuple))
                    or len(value) != 2
                    or not all(math.isfinite(v) for v in value)
                    or value[0] > value[1]
                ):
                    raise ValueError("Objective ranges must be finite and ordered")
                if name == "height_range_m" and value[0] < 0.4:
                    raise ValueError("Height targets must exceed the fall threshold")
            elif not math.isfinite(value) or value <= 0:
                raise ValueError("Objective scalars must be finite and positive")
        if cfg["success"]["hold_s"] > cfg["episode_length_s"]:
            raise ValueError("Success hold exceeds episode duration")
    elif objective:
        raise ValueError("Objective requires a goal-conditioned task ID")
    reset = cfg.get("reset_joint_range", [-0.1, 0.1])
    if len(reset) != 2 or not all(math.isfinite(v) for v in reset) or reset[0] > reset[1]:
        raise ValueError("Invalid joint reset range")
    if cfg.get("reward_profile") not in (None, "survival", "soft_safety", "minimal"):
        raise ValueError("Unknown reward profile")
    if cfg.get("actor_observation", "truth_velocity") not in ("truth_velocity", "proprioceptive"):
        raise ValueError("Unknown actor observation profile")
    actuator = cfg.get("actuator", {})
    if set(actuator) - {
        "mode",
        "delay_steps",
        "no_load_speed_rad_s",
        "parameter_file",
        "allow_unidentified",
    }:
        raise ValueError("Unknown actuator field")
    mode = actuator.get("mode", "implicit")
    if mode not in ("implicit", "explicit_pd", "bam"):
        raise ValueError("Unknown actuator mode")
    delay = actuator.get("delay_steps", [0, 0])
    if (
        not isinstance(delay, (list, tuple))
        or len(delay) != 2
        or any(type(v) is not int for v in delay)
        or not 0 <= delay[0] <= delay[1] <= 1000
    ):
        raise ValueError("delay_steps must be two ordered integers in [0, 1000]")
    speed = actuator.get("no_load_speed_rad_s")
    if speed is not None and (not math.isfinite(speed) or speed <= 0):
        raise ValueError("no_load_speed_rad_s must be finite and positive")
    if mode == "implicit" and (delay != [0, 0] and delay != (0, 0) or speed is not None):
        raise ValueError("Delay and speed envelope require explicit_pd")
    if mode == "bam":
        from humanoid.bam import load_profile

        if speed is not None:
            raise ValueError(
                "BAM uses electrical voltage/current limits, not a second speed envelope"
            )
        if type(actuator.get("allow_unidentified", False)) is not bool:
            raise ValueError("allow_unidentified must be boolean")
        load_profile(
            actuator.get("parameter_file", ""),
            allow_unidentified=actuator.get("allow_unidentified", False),
        )
    elif set(actuator) & {"parameter_file", "allow_unidentified"}:
        raise ValueError("BAM parameter fields require mode bam")
    timing = cfg.get("timing", {})
    if set(timing) - {"physics_dt_s", "control_dt_s", "substeps"}:
        raise ValueError("Unknown timing field")
    physics_dt = timing.get("physics_dt_s", 0.02)
    control_dt = timing.get("control_dt_s", 0.02)
    if any(not math.isfinite(v) or v <= 0 for v in (physics_dt, control_dt)):
        raise ValueError("Timing periods must be finite and positive")
    ratio = control_dt / physics_dt
    if ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-8):
        raise ValueError("control_dt_s must be an integer multiple of physics_dt_s")
    if type(timing.get("substeps", 2)) is not int or not 1 <= timing.get("substeps", 2) <= 100:
        raise ValueError("substeps must be an integer in [1, 100]")
    contact = cfg.get("contact", {})
    if set(contact) - {
        "robot_friction",
        "ground_friction",
        "constraint_timeconst_s",
        "iterations",
        "tolerance",
    }:
        raise ValueError("Unknown contact/solver parameter")
    for name, value in contact.items():
        if name == "iterations":
            if type(value) is not int or value < 1:
                raise ValueError("Contact iterations must be a positive integer")
        elif not math.isfinite(value) or value <= 0:
            raise ValueError("Contact parameters must be finite and positive")
    if cfg.get("terrain", "flat") != "flat" and "ground_friction" in contact:
        raise ValueError("Ground material override currently supports flat scenes only")
    sensing = cfg.get("sensing", {})
    if set(sensing) - {"proprio_delay_steps", "history_length"}:
        raise ValueError("Unknown sensing parameter")
    lag = sensing.get("proprio_delay_steps", [0, 0])
    if (
        not isinstance(lag, (list, tuple))
        or len(lag) != 2
        or any(type(v) is not int for v in lag)
        or not 0 <= lag[0] <= lag[1] <= 100
    ):
        raise ValueError("Proprioceptive delay must be ordered integer policy steps")
    if (
        type(sensing.get("history_length", 1)) is not int
        or not 1 <= sensing.get("history_length", 1) <= 32
    ):
        raise ValueError("History length must be an integer in [1, 32]")
    dr = cfg.get("randomization", {})
    gains = cfg.get("pd_gains", {})
    if set(gains) - {"stiffness_scale", "damping_scale"} or any(
        not math.isfinite(value) or value <= 0 for value in gains.values()
    ):
        raise ValueError("PD gain scales must be finite and positive")
    if set(dr) - {"friction_ratio", "torso_mass_shift_kg", "stiffness_scale", "damping_scale"}:
        raise ValueError("Unsupported randomization parameter")
    for key, pair in dr.items():
        lo, hi = pair
        if not all(math.isfinite(x) for x in pair) or lo > hi:
            raise ValueError(f"Invalid randomization range: {key}")
        if key != "torso_mass_shift_kg" and lo <= 0:
            raise ValueError(f"Randomization ratio must be positive: {key}")
        if key == "torso_mass_shift_kg" and lo < -2:
            raise ValueError("Torso mass shifts below -2 kg are outside the verified range")
    controller = cfg.get("controller", {})
    if set(controller) - {
        "type",
        "kp",
        "kd",
        "ankle_bias_rad",
        "knee_bias_rad",
        "residual_scale",
        "coefficients_rad",
        "max_position_rad",
    }:
        raise ValueError("Unsupported controller field")
    if controller.get("type", "none") not in (
        "none",
        "nominal_pose",
        "ankle_feedback",
        "linear_feedback",
    ):
        raise ValueError("Unknown base controller")
    if controller.get("type") == "linear_feedback":
        if set(controller) != {"type", "coefficients_rad", "max_position_rad"}:
            raise ValueError("Linear feedback requires coefficients_rad and max_position_rad")
        audited = {j["name"] for j in read_yaml(ROOT / "configs/robots/g1_29dof.yaml")["joints"]}
        coefficients = controller["coefficients_rad"]
        if not isinstance(coefficients, dict) or not coefficients or set(coefficients) - audited:
            raise ValueError("Feedback coefficients must name audited G1 joints")
        for values in coefficients.values():
            if (
                not isinstance(values, list)
                or len(values) != 5
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in values
                )
            ):
                raise ValueError("Each joint needs five finite feedback coefficients")
        cap = controller["max_position_rad"]
        if not math.isfinite(cap) or not 0 < cap <= cfg["action_scale"] * cfg["action_clip"]:
            raise ValueError("Feedback cap must fit the target action range")
    elif set(controller) & {"coefficients_rad", "max_position_rad"}:
        raise ValueError("Feedback coefficient fields require linear_feedback")
    if not 0 <= controller.get("residual_scale", 1.0) <= 1:
        raise ValueError("residual_scale must be between zero and one")
    if any(
        not math.isfinite(v) for k, v in controller.items() if k not in ("type", "coefficients_rad")
    ):
        raise ValueError("Controller parameters must be finite")
    if any(controller.get(k, 0) < 0 for k in ("kp", "kd")):
        raise ValueError("Feedback gains must be nonnegative")
    residual = cfg.get("residual")
    if residual is not None:
        if cfg["action_clip"] != 1.0:
            raise ValueError("Explicit residual policy uses normalized [-1, 1] actions")
        if set(residual) - {"max_position_rad", "joint_names", "enabled"}:
            raise ValueError("Unknown residual field")
        budget = residual.get("max_position_rad", 0)
        if not math.isfinite(budget) or not 0 < budget <= cfg["action_scale"] * cfg["action_clip"]:
            raise ValueError("Residual position budget must be positive and within action range")
        if controller.get("type") not in ("nominal_pose", "ankle_feedback", "linear_feedback"):
            raise ValueError("Residual RL requires an explicit base controller")
        if controller.get("residual_scale", 1.0) != 1.0:
            raise ValueError("Use max_position_rad instead of legacy residual_scale")
        if type(residual.get("enabled", True)) is not bool:
            raise ValueError("Residual enabled must be boolean")
        if "joint_names" in residual:
            names = residual["joint_names"]
            audited = {
                j["name"] for j in read_yaml(ROOT / "configs/robots/g1_29dof.yaml")["joints"]
            }
            if (
                not isinstance(names, list)
                or not names
                or any(not isinstance(n, str) for n in names)
                or len(set(names)) != len(names)
                or set(names) - audited
            ):
                raise ValueError("Residual joint_names must be unique audited G1 joints")
    if set(cfg.get("shield", {})) - {"type"}:
        raise ValueError("Unknown shield field")
    if cfg.get("shield", {}).get("type", "none") not in ("none", "pd_target"):
        raise ValueError("Unknown shield")
    if cfg.get("terrain", "flat") not in ("flat", "rough", "stairs", "slope"):
        raise ValueError("Unknown terrain")
    if "push" in cfg:
        push = cfg["push"]
        if set(push) != {"start_s", "duration_s", "force_n"}:
            raise ValueError("Push requires start_s, duration_s and world-frame force_n")
        if push["start_s"] < 0 or push["duration_s"] <= 0 or len(push["force_n"]) != 3:
            raise ValueError("Invalid push timing or force")
        if not all(
            math.isfinite(x) for x in [push["start_s"], push["duration_s"], *push["force_n"]]
        ):
            raise ValueError("Non-finite push specification")
    distribution = cfg.get("push_distribution")
    if distribution is not None:
        required = {
            "start_range_s",
            "duration_s",
            "force_range_n",
            "curriculum_steps",
        }
        if (
            task != "H3"
            or not required.issubset(distribution)
            or set(distribution) - required - {"scenarios"}
        ):
            raise ValueError(
                "H3 push distribution requires timing, force range and curriculum steps"
            )
        for name in ("start_range_s", "force_range_n"):
            pair = distribution[name]
            if (
                len(pair) != 2
                or not all(math.isfinite(v) and v >= 0 for v in pair)
                or pair[0] > pair[1]
            ):
                raise ValueError("Invalid push distribution range")
        period = timing.get("control_dt_s", 0.02)
        duration = distribution["duration_s"]
        if (
            not math.isfinite(duration)
            or duration <= 0
            or not math.isclose(duration / period, round(duration / period), abs_tol=1e-6)
        ):
            raise ValueError("Push duration must align with the control period")
        if distribution["start_range_s"][1] + duration + 0.5 > cfg["episode_length_s"]:
            raise ValueError("Push distribution leaves no recovery window")
        if (
            type(distribution["curriculum_steps"]) is not int
            or distribution["curriculum_steps"] < 0
        ):
            raise ValueError("Curriculum steps must be a nonnegative integer")
        if "scenarios" in distribution:
            scenarios = distribution["scenarios"]
            if not isinstance(scenarios, list) or not scenarios:
                raise ValueError("Scenarios must be a nonempty list")
            for scenario in scenarios:
                if set(scenario) != {"force_n", "probability"}:
                    raise ValueError("A scenario requires force_n and probability")
                force, probability = scenario["force_n"], scenario["probability"]
                if (
                    len(force) != 3
                    or not all(math.isfinite(v) for v in force)
                    or force[2] != 0
                    or not math.isfinite(probability)
                    or probability <= 0
                ):
                    raise ValueError("Invalid horizontal scenario force or probability")
                magnitude = math.hypot(*force[:2])
                lo, hi = distribution["force_range_n"]
                if magnitude > hi + 1e-6 or (magnitude > 0 and magnitude < lo - 1e-6):
                    raise ValueError("Scenario force outside declared distribution range")
            if not math.isclose(sum(s["probability"] for s in scenarios), 1.0, abs_tol=1e-6):
                raise ValueError("Scenario probabilities must sum to one")
            if distribution["curriculum_steps"]:
                raise ValueError("Discrete evidence scenarios require curriculum_steps=0")
    return cfg
