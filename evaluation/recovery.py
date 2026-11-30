"""Frozen-state H3 evaluation, independent of policy RNG and reset histories."""

from copy import deepcopy

import numpy as np
import torch

from humanoid.config import ROOT, read_yaml
from humanoid.provenance import write_json
from evaluation.protocol import fingerprint


def validate_bank(bank):
    """Reject malformed or physically inconsistent replay inputs before physics."""
    if bank.get("schema_version") != 1 or bank.get("task") != "H3":
        raise ValueError("Expected H3 case-bank schema version 1")
    period, horizon = bank["control_dt_s"], bank["horizon_s"]
    if not np.isfinite(period) or not np.isfinite(horizon) or not 0 < period < horizon:
        raise ValueError("Invalid bank timing")
    if not np.isclose(horizon / period, round(horizon / period)):
        raise ValueError("Bank horizon must align with policy steps")
    cases = bank["cases"]
    if [case["id"] for case in cases] != list(range(len(cases))):
        raise ValueError("Case IDs must be contiguous and unique")
    magnitudes = []
    for case in cases:
        for field, length in (("q", 29), ("dq", 29), ("root_state", 13), ("force_n", 3)):
            values = np.asarray(case[field], dtype=float)
            if values.shape != (length,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid case-bank field {field}")
        if not np.isclose(np.linalg.norm(case["root_state"][3:7]), 1.0, atol=1e-5):
            raise ValueError("Root quaternion must be normalized wxyz")
        for field in ("start_s", "duration_s", "force_magnitude_n"):
            if not np.isfinite(case[field]) or case[field] < 0:
                raise ValueError("Invalid push timing or magnitude")
        if case["duration_s"] <= 0 or case["start_s"] + case["duration_s"] + 0.5 > horizon:
            raise ValueError("Case has no recovery window")
        if any(
            not np.isclose(case[key] / period, round(case[key] / period))
            for key in ("start_s", "duration_s")
        ):
            raise ValueError("Pulse must align with policy steps")
        if not np.isclose(np.linalg.norm(case["force_n"]), case["force_magnitude_n"], atol=1e-5):
            raise ValueError("Case force vector and magnitude disagree")
        magnitudes.append(case["force_magnitude_n"])
    if not any(value == 0 for value in magnitudes) or not any(value > 0 for value in magnitudes):
        raise ValueError("Recovery bank needs quiet and pushed cases")
    return bank


def case_bank(forces, *, seed, diagonal=False, repeats=1):
    rng = np.random.default_rng(seed)
    asset = read_yaml(ROOT / "configs/robots/g1_29dof.yaml")
    home = np.array([j["home_rad"] for j in asset["joints"]])
    cases = []
    for force in [0.0, *forces]:
        for direction in range(4):
            for repeat in range(repeats):
                angle = direction * np.pi / 2 + (np.pi / 4 if diagonal else 0.0)
                cases.append(
                    {
                        "id": len(cases),
                        "force_magnitude_n": float(force),
                        "force_n": [
                            float(force * np.cos(angle)),
                            float(force * np.sin(angle)),
                            0.0,
                        ],
                        "start_s": float(rng.integers(40, 61) * 0.02),
                        "duration_s": 0.12,
                        "q": (home + rng.uniform(-0.05, 0.05, 29)).astype(np.float32).tolist(),
                        "dq": [0.0] * 29,
                        "root_state": [
                            0.0,
                            0.0,
                            float(np.float32(0.76)),
                            1.0,
                            0.0,
                            0.0,
                            0.0,
                            *([0.0] * 6),
                        ],
                        "direction_rad": float(angle),
                        "repeat": repeat,
                    }
                )
    return {
        "schema_version": 1,
        "task": "H3",
        "horizon_s": 4.0,
        "control_dt_s": 0.02,
        "seed": seed,
        "cases": cases,
        "phase": "diagonal_test" if diagonal else "development",
    }


def training_spec(force_range):
    spec = read_yaml(ROOT / "configs/tasks/h3_residual_rl.yaml")
    spec.update(episode_length_s=4.0, reward_profile="minimal", rewards={})
    spec["push"] = {
        "start_s": 1.0,
        "duration_s": 0.12,
        "force_n": [float(force_range[1]), 0.0, 0.0],
    }
    spec["push_distribution"] = {
        "start_range_s": [0.8, 1.2],
        "duration_s": 0.12,
        "force_range_n": list(force_range),
        "curriculum_steps": 400,
    }
    return spec


def features(data):
    return torch.cat(
        [
            torch.ones_like(data.root_ang_vel_b[:, :1]),
            data.projected_gravity_b[:, :2],
            data.root_ang_vel_b[:, :2],
        ],
        -1,
    )


@torch.inference_mode()
def evaluate_bank(
    spec,
    bank,
    *,
    output,
    actor_path=None,
    disable_residual=False,
    constant_rad=None,
    linear_rad=None,
    gain_schedule=None,
    record_history=False,
):
    """First full episodes, same exact q/dq/root/pulse in every method/model."""
    from humanoid.environments import make_env_cfg
    from humanoid.runtime import BenchmarkEnv
    from humanoid.provenance import archive_source, system_info, sha256
    from evaluation.metrics import measure

    validate_bank(bank)
    spec = deepcopy(spec)
    spec.pop("push_distribution", None)
    spec["episode_length_s"] = bank["horizon_s"]
    spec["push"] = {"start_s": 0.8, "duration_s": 0.12, "force_n": [0.0, 0.0, 0.0]}
    if disable_residual:
        spec["residual"]["enabled"] = False
    output.mkdir(parents=True, exist_ok=False)
    source_hash = archive_source(output)
    env = None
    try:
        cfg = make_env_cfg(
            "H3", config=spec, num_envs=len(bank["cases"]), evaluation=True, seed=bank["seed"]
        )
        cfg.sim.rigid.batch_dofs_info = True  # Controller gain-law comparison uses per-slot gains.
        env = BenchmarkEnv(cfg, spec=spec, device="cpu")
        if abs(env.step_dt - bank["control_dt_s"]) > 1e-9:
            raise ValueError("Frozen bank and controller periods differ")
        env.reset(seed=bank["seed"])
        robot = env.scene["robot"]
        history_joint_names = [
            f"left_{name}_joint" for name in ("ankle_pitch", "ankle_roll", "hip_pitch", "hip_roll")
        ]
        history_ids = [robot.joint_names.index(name) for name in history_joint_names]

        def history_state():
            data = robot.data
            return torch.cat(
                [
                    data.projected_gravity_b[:, :2],
                    data.root_ang_vel_b[:, :2],
                    data.joint_pos[:, history_ids],
                    data.joint_vel[:, history_ids],
                ],
                -1,
            ).clone()

        histories = [
            dict(case_id=c["id"], states=[], actions=[], context=[]) for c in bank["cases"]
        ]
        q = torch.tensor([c["q"] for c in bank["cases"]], dtype=torch.float32)
        dq = torch.tensor([c["dq"] for c in bank["cases"]], dtype=torch.float32)
        root = torch.tensor([c["root_state"] for c in bank["cases"]], dtype=torch.float32)
        robot.write_joint_state_to_sim(q, dq)
        robot.write_root_state_to_sim(root)
        torch.testing.assert_close(robot.data.joint_pos, q, rtol=0, atol=1e-6)
        torch.testing.assert_close(robot.data.joint_vel, dq, rtol=0, atol=1e-6)
        torch.testing.assert_close(robot.data.root_state_w, root, rtol=0, atol=1e-6)
        env.push_plan = {
            "start_step": torch.tensor([round(c["start_s"] / env.step_dt) for c in bank["cases"]]),
            "duration_steps": torch.tensor(
                [round(c["duration_s"] / env.step_dt) for c in bank["cases"]]
            ),
            "force_n": torch.tensor([c["force_n"] for c in bank["cases"]], dtype=torch.float32),
        }
        env.scene.update(dt=0.0)
        env.observation_manager.compute(update_history=True)
        actor = torch.jit.load(str(actor_path)).eval() if actor_path else None
        n = env.num_envs
        active, exposed = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        steps, hold = torch.zeros(n), torch.zeros(n)
        recovered_at = torch.full((n,), -1.0)
        peak_tilt, peak_distance, energy, impulse = [torch.zeros(n) for _ in range(4)]
        residual_sum, residual_sq = torch.zeros(n, 29), torch.zeros(n, 29)
        xxt, xyt = torch.zeros(5, 5), torch.zeros(5, 29)
        rows, sample_trace = [], []
        ends = (env.push_plan["start_step"] + env.push_plan["duration_steps"]) * env.step_dt
        base_kp, base_kd = env.action_pipeline.kp.clone(), env.action_pipeline.kd.clone()
        for step in range(env.max_episode_length):
            data = robot.data
            previous_state = history_state() if record_history else None
            x = features(data)
            if constant_rad is not None:
                action = (
                    torch.tensor(constant_rad).expand(n, -1) / spec["residual"]["max_position_rad"]
                )
            elif linear_rad is not None:
                action = (x @ torch.tensor(linear_rad)) / spec["residual"]["max_position_rad"]
            else:
                action = actor(env.get_observations()["actor"]) if actor else torch.zeros(n, 29)
            if gain_schedule:
                tilt = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1))
                ratio = torch.where(
                    tilt > gain_schedule["threshold_rad"], gain_schedule["boost"], 1.0
                )[:, None]
                entity, ids = robot.gs_entity, robot.indexing.joint_dofs_idx
                entity.set_dofs_kp(base_kp * ratio, ids)
                entity.set_dofs_kv(base_kd * ratio.sqrt(), ids)
            _, _, term, trunc, _ = env.step(action.clamp(-1, 1))
            if record_history:
                # Upstream auto-resets terminal slots. Never fit a transition
                # from a pre-terminal state to a reset state.
                next_state = history_state()
                applied = env.last_projection.action[:, history_ids] * spec["action_scale"]
                for slot in (active & ~term & ~trunc).nonzero().flatten().tolist():
                    record = histories[slot]
                    if not record["states"]:
                        record["states"].append(previous_state[slot].tolist())
                    record["states"].append(next_state[slot].tolist())
                    record["actions"].append(applied[slot].tolist())
                    record["context"].append(env.last_push_force[slot, :2].tolist())
            metrics = measure(env, torch.zeros(n, 3))
            if any(not torch.isfinite(v).all() for v in metrics.values()):
                raise FloatingPointError("Non-finite H3 metric")
            peak_tilt = torch.maximum(peak_tilt, metrics["tilt_rad"] * active)
            peak_distance = torch.maximum(peak_distance, metrics["root_displacement_m"] * active)
            energy += metrics["power_w"] * env.step_dt * active
            impulse += env.last_push_impulse.norm(dim=-1) * active
            exposed |= (env.last_push_force.norm(dim=-1) > 0) & active
            steps += active
            stable = (metrics["tilt_rad"] < 0.35) & (metrics["linear_error_m_s"] < 0.2)
            hold = torch.where(
                stable & active & exposed & (steps * env.step_dt >= ends), hold + env.step_dt, 0.0
            )
            reached = (hold + 1e-6 >= 0.5) & (recovered_at < 0)
            recovered_at[reached] = (steps * env.step_dt - ends - 0.5)[reached].clamp(min=0)
            correction = env.last_projection.residual_action
            if correction is not None:
                rad = correction * spec["action_scale"]
                residual_sum += rad * active[:, None]
                residual_sq += rad.square() * active[:, None]
                xxt += x[active].T @ x[active]
                xyt += x[active].T @ rad[active]
            if step % 25 == 0:
                write_json(
                    output / "progress.json",
                    {"control_step": step, "active_cases": int(active.sum())},
                )
            if step % 10 == 0:
                sample_trace.append(
                    {"time_s": (step + 1) * env.step_dt, "tilt_rad": metrics["tilt_rad"].tolist()}
                )
            done = term | trunc
            for slot in (done & active).nonzero().flatten().tolist():
                case = bank["cases"][slot]
                quiet = case["force_magnitude_n"] == 0
                passed = bool(trunc[slot]) and not bool(term[slot])
                passed &= peak_tilt[slot] <= spec["success"]["max_tilt_rad"]
                passed &= peak_distance[slot] <= spec["success"]["max_root_displacement_m"]
                passed &= quiet or bool(exposed[slot] and recovered_at[slot] >= 0)
                rows.append(
                    {
                        "case_id": case["id"],
                        "force_n": case["force_magnitude_n"],
                        "expected_impulse_ns": case["force_magnitude_n"] * case["duration_s"],
                        "actual_impulse_ns": float(impulse[slot]),
                        "success": int(passed),
                        "terminated": int(term[slot]),
                        "push_exposed": bool(exposed[slot]),
                        "duration_s": float(steps[slot] * env.step_dt),
                        "max_tilt_rad": float(peak_tilt[slot]),
                        "max_displacement_m": float(peak_distance[slot]),
                        "recovery_s": float(recovered_at[slot])
                        if recovered_at[slot] >= 0
                        else None,
                        "energy_j": float(energy[slot]),
                        "mean_residual_rad": (residual_sum[slot] / steps[slot]).tolist(),
                    }
                )
            active &= ~done
            if not active.any():
                break
            if done.any():
                env.reset(env_ids=done.nonzero().flatten())
        if active.any():
            raise RuntimeError("Frozen evaluation did not terminate every first episode")
        rows.sort(key=lambda r: r["case_id"])
        mean = residual_sum.sum(0) / steps.sum()
        mean_sq = residual_sq.sum(0) / steps.sum()
        diagnostics = {
            "mean_residual_rad": mean.tolist(),
            "constant_energy_fraction": float(mean.square().sum() / mean_sq.sum().clamp(min=1e-12)),
            "linear_coefficients_rad": torch.linalg.solve(xxt + 1e-5 * torch.eye(5), xyt).tolist(),
        }
        summary = summarize(rows)
        summary["simulated_control_transitions"] = (step + 1) * n
        summary["active_first_episode_transitions"] = int(steps.sum())
        write_json(output / "episodes.json", rows)
        write_json(output / "summary.json", summary)
        write_json(output / "residual_diagnostics.json", diagnostics)
        write_json(output / "trace.json", sample_trace)
        if record_history:
            write_json(
                output / "history.json",
                {
                    "episodes": histories,
                    "joint_names": history_joint_names,
                    "state": "gravity_xy, angular_velocity_xy, joint_position_4, joint_velocity_4",
                    "action": "applied_target_offset_rad_4 (not measured motor torque)",
                    "context": "simulator-known external force_xy_N; not an actor input",
                    "terminal_transitions_excluded": True,
                },
            )
        write_json(
            output / "manifest.json",
            {
                "spec": spec,
                "bank_sha256": fingerprint(bank),
                "source_snapshot_sha256": source_hash,
                "system": system_info(),
                "actor": str(actor_path),
                "actor_sha256": sha256(actor_path) if actor_path else None,
                "constant_rad": constant_rad,
                "linear_rad": linear_rad,
                "gain_schedule": gain_schedule,
                "record_history": record_history,
                "first_episodes_only": True,
            },
        )
        write_json(output / "status.json", {"completed": True})
        return summary, diagnostics
    except BaseException as error:
        write_json(output / "status.json", {"completed": False, "error": str(error)})
        raise
    finally:
        if env is not None:
            env.close()


def summarize(rows):
    levels = sorted({r["force_n"] for r in rows})
    by_force = {
        str(level): {
            "n": sum(r["force_n"] == level for r in rows),
            "success_rate": float(np.mean([r["success"] for r in rows if r["force_n"] == level])),
        }
        for level in levels
    }
    pushed = [r for r in rows if r["force_n"] > 0]
    passed = [r for r in pushed if r["success"]]
    robust = 0.0
    for level in levels:
        if level and by_force[str(level)]["success_rate"] == 1.0:
            robust = level
        elif level:
            break
    return {
        "n": len(rows),
        "success_rate": float(np.mean([r["success"] for r in pushed])),
        "quiet_success_rate": float(np.mean([r["success"] for r in rows if r["force_n"] == 0])),
        "by_force": by_force,
        "all_direction_force_limit_n": robust,
        "mean_recovery_s_successes": float(np.mean([r["recovery_s"] for r in passed]))
        if passed
        else None,
        "mean_energy_j": float(np.mean([r["energy_j"] for r in rows])),
        "mean_energy_j_successes": float(np.mean([r["energy_j"] for r in rows if r["success"]]))
        if any(r["success"] for r in rows)
        else None,
        "pre_exposure_failures": sum(not r["push_exposed"] for r in pushed),
    }
