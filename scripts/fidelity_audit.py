"""Exercise actual reward contributions and actuator state in Genesis."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="H1")
    parser.add_argument("--task-config")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ppo", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    import torch
    from humanoid.config import ROOT, task_config
    from humanoid.environments import make_env
    from humanoid.provenance import archive_source, write_json, system_info
    from humanoid.robots import validate_robot
    from evaluation.metrics import measure

    torch.set_num_threads(4)
    spec = task_config(args.task, args.task_config)
    if spec.get("reward_profile") != "minimal":
        spec["reward_profile"], spec["rewards"] = "minimal", {}
    args.output.mkdir(parents=True, exist_ok=False)
    source_hash = archive_source(args.output)
    env = None
    rows, contributions = [], {}
    try:
        env = make_env(args.task, config=spec, num_envs=2, device="cpu", evaluation=not args.ppo)
        robot = validate_robot(env)
        obs, _ = env.reset(seed=1600)
        with torch.inference_mode():
            for step in range(args.steps):
                # Deterministic low-amplitude excitation makes the slew and
                # effort costs observable; it is NOT a trained policy.
                actions = torch.full((2, 29), 0.02 if step % 8 < 4 else -0.02)
                obs, reward, term, trunc, _ = env.step(actions)
                rates = dict(
                    (name, value[0])
                    for name, value in env.reward_manager.get_active_iterable_terms(0)
                )
                reconstructed = sum(rates.values()) * env.step_dt
                if abs(reconstructed - float(reward[0])) > 1e-5:
                    raise AssertionError(
                        "Reward decomposition does not reconstruct returned reward"
                    )
                for name, value in rates.items():
                    contributions[name] = contributions.get(name, 0.0) + value * env.step_dt
                row = {"step": step, "reward": float(reward[0]), "weighted_rates": rates}
                for name, value in measure(
                    env, env.command_manager.get_command("base_velocity")
                ).items():
                    if not torch.isfinite(value).all():
                        raise FloatingPointError(name)
                    row[name] = float(value[0])
                rows.append(row)
                bam = [a for a in env.scene["robot"].actuators if hasattr(a, "drive")]
                for actuator in bam:
                    friction = actuator._entity.gs_entity.get_dofs_frictionloss(actuator._dofs_idx)
                    torch.testing.assert_close(friction, actuator.friction_limit)
                    assert torch.isfinite(actuator.drive.current).all()
                done = term | trunc
                if done.any():
                    env.reset(env_ids=done.nonzero(as_tuple=False).flatten())
            if hasattr(env, "bam_supply"):
                bam = [a for a in env.scene["robot"].actuators if hasattr(a, "drive")]
                saved = [a.drive.current[1].clone() for a in bam]
                cursors = [a.delay.cursor for a in bam]
                env.reset(env_ids=torch.tensor([0]))
                for a, old, cursor in zip(bam, saved, cursors):
                    assert not a.drive.current[0].any()
                    torch.testing.assert_close(a.drive.current[1], old)
                    assert a.delay.cursor == cursor
        if args.ppo:
            from algorithms.ppo import make_runner, runner_config

            cfg = runner_config(ROOT / "configs/algorithms/ppo_smoke.yaml")
            runner = make_runner(env, cfg, str(args.output))
            runner.learn(num_learning_iterations=2, init_at_random_ep_len=False)
            runner.save(str(args.output / "model_smoke.pt"))
        write_json(
            args.output / "audit.json",
            {
                "spec": spec,
                "robot": robot,
                "system": system_info(),
                "source_snapshot_sha256": source_hash,
                "actor_shape": list(obs["actor"].shape),
                "critic_shape": list(obs["critic"].shape),
                "reward_terms": list(contributions),
                "integrated_contributions_slot0": contributions,
                "rows": rows,
                "ppo_iterations": 2 if args.ppo else 0,
                "hardware_fidelity_validated": False,
                "policy_convergence_claimed": False,
            },
        )
        write_json(args.output / "status.json", {"audit_completed": True})
    except BaseException as error:
        write_json(args.output / "status.json", {"audit_completed": False, "error": str(error)})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
