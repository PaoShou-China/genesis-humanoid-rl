"""Paired cold-reset closed-loop response probes in Genesis."""

import numpy as np
import torch

from evaluation.recovery import training_spec
from humanoid.environments import make_env_cfg
from humanoid.runtime import BenchmarkEnv


class Assay:
    def __init__(self, actuator, actor):
        self.actor = actor
        spec = training_spec([30.0, 120.0])
        spec.pop("push_distribution")
        spec.update(episode_length_s=2.0, actuator=actuator)
        spec["push"] = {"start_s": 0.8, "duration_s": 0.12, "force_n": [0.0] * 3}
        self.spec = spec
        cfg = make_env_cfg("H3", config=spec, num_envs=8, seed=17400, evaluation=True)
        self.env = BenchmarkEnv(cfg, spec=spec, device="cpu")
        self.robot = self.env.scene["robot"]
        self.bound = spec["residual"]["max_position_rad"]
        names = self.robot.joint_names
        self.vectors = torch.zeros(29, 2)
        for col, joint in enumerate(("ankle_pitch_joint", "hip_pitch_joint")):
            for side in ("left", "right"):
                self.vectors[names.index(f"{side}_{joint}"), col] = 2**-0.5

    def basis(self):
        data = self.robot.data
        ankle = self.vectors[:, 0].expand(8, -1)
        hip = self.vectors[:, 1].expand(8, -1)
        return torch.stack(
            [
                ankle,
                hip,
                ankle * data.projected_gravity_b[:, :1],
                ankle * data.root_ang_vel_b[:, 1:2],
            ],
            -1,
        )

    @torch.inference_mode()
    def rollout(self, bank, teacher_scale=0.0, coeff=None, reconstruct=False):
        env, robot = self.env, self.robot
        env.reset(seed=bank["seed"])
        q = torch.tensor([c["q"] for c in bank["cases"]])
        dq = torch.tensor([c["dq"] for c in bank["cases"]])
        root = torch.tensor([c["root_state"] for c in bank["cases"]])
        robot.write_joint_state_to_sim(q, dq)
        robot.write_root_state_to_sim(root)
        env.push_plan = {
            "start_step": torch.tensor([round(c["start_s"] / env.step_dt) for c in bank["cases"]]),
            "duration_steps": torch.full((8,), 6),
            "force_n": torch.tensor([c["force_n"] for c in bank["cases"]]),
        }
        env.scene.update(dt=0.0)
        obs = env.observation_manager.compute(update_history=True)
        response, actions, bases = [], [], []
        max_tilt = torch.zeros(8)
        max_displacement = torch.zeros(8)
        impulse = torch.zeros(8)
        clipped = 0
        for _ in range(100):
            basis = self.basis()
            raw = self.actor(obs["actor"]).clamp(-1, 1) * self.bound
            simple = (
                basis @ torch.tensor(coeff, dtype=torch.float32)
                if coeff is not None
                else torch.zeros_like(raw)
            )
            correction = teacher_scale * raw + simple
            if reconstruct:
                # Keep a canonical total: mathematically equivalent branch
                # cancellation is not bitwise equivalent in float32.
                correction = simple + (raw - simple) if reconstruct == "naive" else raw
            clipped += int((correction.abs() > self.bound).sum())
            actions.append(raw.numpy().copy())
            bases.append(basis.numpy().copy())
            obs, _, term, _, _ = env.step(correction.clamp(-self.bound, self.bound) / self.bound)
            data = robot.data
            position = data.root_pos_w[:, :2] - root[:, :2]
            vector = torch.cat(
                [
                    data.projected_gravity_b[:, :2] / 0.35,
                    position / 0.25,
                    data.root_lin_vel_b[:, :2] / 0.2,
                ],
                -1,
            )
            if not torch.isfinite(vector).all():
                raise FloatingPointError("Non-finite response")
            response.append(vector.numpy().copy())
            max_tilt = torch.maximum(
                max_tilt, torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1))
            )
            max_displacement = torch.maximum(max_displacement, position.norm(dim=-1))
            impulse += env.last_push_impulse.norm(dim=-1)
            if term.any():
                raise RuntimeError(
                    "A probe fell: fixed-horizon derivative assay invalid; failure preserved"
                )
        expected = torch.tensor([c["force_magnitude_n"] * c["duration_s"] for c in bank["cases"]])
        torch.testing.assert_close(impulse, expected, atol=1e-5, rtol=1e-5)
        return {
            "response": np.asarray(response, dtype=float),
            "actions": np.asarray(actions, dtype=float),
            "basis": np.asarray(bases, dtype=float),
            "max_tilt_rad": float(max_tilt.max()),
            "max_displacement_m": float(max_displacement.max()),
            "clipped_entries": clipped,
        }
