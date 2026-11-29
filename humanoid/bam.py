"""BAM friction-budget equations and an explicit electrical current-loop model.

Equations: Duclusaud et al., ICRA 2025, arXiv:2410.08650v2. This is an
independent PyTorch implementation, not the official BAM simulator/controller.
Parameters are joint-side effective motor constants; firmware must be identified.
"""

import math
import re

import torch

from humanoid.config import ROOT, read_yaml
from humanoid.provenance import sha256


def friction_budget(velocity, motor_torque, external_torque, p):
    """M1–M6 budgets in Nm; external torque uses the paper's signed convention.

    A budget is nonnegative resistance capacity, NOT an applied signed torque.
    Load-dependent variants require a valid external generalized load estimate.
    """
    model = p["model"]
    result = p.get("kv", 0.0) * velocity.abs() + p.get("kc", 0.0)
    if model == "m1":
        return torch.zeros_like(velocity) + result
    if model in ("m3", "m4", "m5", "m6") and external_torque is None:
        raise ValueError("Load-dependent friction requires signed external torque")
    if model == "m3":
        return result + p["kl"] * (motor_torque - external_torque).abs()
    decay = torch.exp(-(velocity.abs() / p["vs"]).pow(p["alpha"]))
    if model == "m2":
        return result + decay * p["kcs"]
    if model == "m4":
        load = (motor_torque - external_torque).abs()
        return result + p["kl"] * load + decay * (p["kcs"] + p["kls"] * load)
    if model in ("m5", "m6"):
        dynamic = (p["km"] * motor_torque - p["ke"] * external_torque).abs()
        static = (p["kms"] * motor_torque - p["kes"] * external_torque).abs()
        quadratic = 0.0
        if model == "m6":
            quadratic = torch.where(
                motor_torque.abs() > external_torque.abs(),
                p["keq"] * external_torque.square(),
                p["kmq"] * motor_torque.square(),
            )
        return result + dynamic + decay * (p["kcs"] + static + quadratic)
    raise ValueError(f"Unknown BAM friction model: {model}")


def load_profile(path, *, allow_unidentified=False):
    from pathlib import Path

    path = Path(path).expanduser()
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    profile = read_yaml(path)
    if (
        set(profile) != {"schema_version", "calibration", "supply", "groups"}
        or profile["schema_version"] != 1
    ):
        raise ValueError("Invalid BAM parameter schema")
    calibration = profile["calibration"]
    if calibration.get("status") not in ("identified", "illustrative"):
        raise ValueError("BAM calibration status must be declared")
    if calibration["status"] != "identified" and not allow_unidentified:
        raise ValueError("Unidentified BAM parameters require allow_unidentified: true")
    if calibration["status"] == "identified" and not calibration.get("evidence"):
        raise ValueError("Identified parameters require calibration evidence metadata")
    supply = profile["supply"]
    if set(supply) != {"voltage_v", "minimum_voltage_v", "resistance_ohm"}:
        raise ValueError("Invalid supply parameters")
    if (
        not all(math.isfinite(v) and v >= 0 for v in supply.values())
        or not 0 < supply["minimum_voltage_v"] <= supply["voltage_v"]
    ):
        raise ValueError("Invalid supply voltage/resistance")
    if not isinstance(profile["groups"], dict) or not profile["groups"]:
        raise ValueError("BAM motor groups are required")
    for pattern, motor in profile["groups"].items():
        re.compile(pattern)
        fields = {
            "resistance_ohm",
            "inductance_h",
            "torque_constant_nm_a",
            "back_emf_v_s_rad",
            "current_limit_a",
            "friction",
        }
        if set(motor) != fields:
            raise ValueError("Missing or unknown electrical motor parameters")
        if any(not math.isfinite(motor[k]) or motor[k] <= 0 for k in fields - {"friction"}):
            raise ValueError("Electrical parameters must be finite and positive")
        friction = motor["friction"]
        # Live contact-coupled loads cannot be replaced by a guessed zero.
        if friction.get("model") not in ("m1", "m2"):
            raise ValueError(
                "Genesis BAM adapter currently supports M1/M2; M3–M6 need a load observer"
            )
        expected = {"model", "kc", "kv"} | (
            {"kcs", "vs", "alpha"} if friction["model"] == "m2" else set()
        )
        if set(friction) != expected or any(
            not math.isfinite(v) or v < 0 for k, v in friction.items() if k != "model"
        ):
            raise ValueError("Invalid friction parameters")
        if friction["model"] == "m2" and (friction["vs"] <= 0 or friction["alpha"] <= 0):
            raise ValueError("Stribeck velocity and exponent must be positive")
    return profile, sha256(path)


class ElectricalDrive:
    """Ideal inner current controller with exact held-voltage RL integration.

    Voltage/current limits are explicit. Current protection is idealized; PWM,
    switching losses, firmware bandwidth, temperature and backlash are not modeled.
    """

    def __init__(self, profile, names, initial, dt):
        self.dt = dt
        selected = []
        for name in names:
            matches = [v for pattern, v in profile["groups"].items() if re.fullmatch(pattern, name)]
            if len(matches) != 1:
                raise ValueError(f"Motor groups must cover {name} exactly once")
            selected.append(matches[0])
        self.p = {
            k: initial.new_tensor([m[k] for m in selected]).unsqueeze(0)
            for k in selected[0]
            if k != "friction"
        }
        self.friction = [m["friction"] for m in selected]
        # M1 is M2 with zero Stribeck amplitude. Pack coefficients once so the
        # online path is batched across joints/environments, including on GPU.
        self.friction_parameters = {"model": "m2"}
        for key, default in (("kc", 0.0), ("kv", 0.0), ("kcs", 0.0), ("vs", 1.0), ("alpha", 1.0)):
            self.friction_parameters[key] = initial.new_tensor(
                [f.get(key, default) for f in self.friction]
            ).unsqueeze(0)
        self.current = torch.zeros_like(initial)
        self.voltage = torch.zeros_like(initial)
        self.electrical_power = torch.zeros_like(initial)
        self.copper_loss = torch.zeros_like(initial)

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        for state in (self.current, self.voltage, self.electrical_power, self.copper_loss):
            state[ids] = 0

    def step(self, requested, velocity, effort, supply):
        p = self.p
        limit = torch.minimum(p["current_limit_a"], effort / p["torque_constant_nm_a"])
        target = (requested / p["torque_constant_nm_a"]).clamp(-limit, limit)
        one_minus = -torch.expm1(-p["resistance_ohm"] * self.dt / p["inductance_h"])
        decay = 1 - one_minus
        emf = p["back_emf_v_s_rad"] * velocity
        needed = emf + p["resistance_ohm"] * (target - decay * self.current) / one_minus
        self.voltage.copy_(needed.clamp(-supply, supply))
        self.current.copy_(
            (decay * self.current + one_minus * (self.voltage - emf) / p["resistance_ohm"]).clamp(
                -limit, limit
            )
        )
        torque = self.current * p["torque_constant_nm_a"]
        self.electrical_power.copy_(self.voltage * self.current)
        self.copper_loss.copy_(self.current.square() * p["resistance_ohm"])
        return torque, friction_budget(velocity, torque, None, self.friction_parameters)


class SharedSupply:
    """One supply per robot, frozen across actuator groups within a physics tick."""

    def __init__(self, profile, drives):
        self.p, self.drives = profile["supply"], drives
        self.voltage = torch.full_like(drives[0].current[:, :1], self.p["voltage_v"])
        self.tick = -1

    def get(self, tick):
        if tick != self.tick:
            demand = sum(d.electrical_power.clamp(min=0).sum(-1, keepdim=True) for d in self.drives)
            current = demand / self.voltage.clamp(min=self.p["minimum_voltage_v"])
            self.voltage.copy_(
                (self.p["voltage_v"] - self.p["resistance_ohm"] * current).clamp(
                    min=self.p["minimum_voltage_v"]
                )
            )
            self.tick = tick
        return self.voltage

    def reset(self, ids):
        self.voltage[ids] = self.p["voltage_v"]


def critic_motor_state(env):
    """Privileged electrical state; actor does not receive current/supply truth."""
    robot = env.scene["robot"]
    current = torch.zeros(env.num_envs, len(robot.joint_names), device=env.device)
    bam = [a for a in robot.actuators if hasattr(a, "drive")]
    for actuator in bam:
        current[:, actuator.joint_ids] = actuator.drive.current
    voltage = (
        env.bam_supply.voltage
        if hasattr(env, "bam_supply")
        else torch.full((env.num_envs, 1), bam[0].profile["supply"]["voltage_v"], device=env.device)
    )
    return torch.cat([current, voltage], -1)
