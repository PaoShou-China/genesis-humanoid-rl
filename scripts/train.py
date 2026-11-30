"""Train or resume actual RSL-RL PPO on GenesisLab H1/H2."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from algorithms.ppo import make_runner, runner_config
from humanoid.config import task_config, TASKS
from humanoid.environments import make_env
from humanoid.provenance import archive_source, system_info, write_json
from humanoid.robots import validate_robot


def main() -> None:
    """Create a uniquely named run with resolved configuration and provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASKS), default="H2")
    parser.add_argument("--task-config")
    parser.add_argument("--ppo-config")
    parser.add_argument(
        "--method",
        choices=["ppo", "residual"],
        help="Optional method preset; task physics and objective stay unchanged",
    )
    parser.add_argument(
        "--reward-profile", choices=["minimal"], help="One target and two normalized costs"
    )
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--critic-warmup", choices=["none", "base", "initial"], default="none")
    parser.add_argument(
        "--warmup-steps", type=int, default=0, help="Vector steps, separate from PPO rollouts"
    )
    parser.add_argument("--warmup-updates", type=int, default=0)
    parser.add_argument("--warmup-batch-size", type=int, default=32)
    parser.add_argument("--warmup-seed", type=int, default=100000)
    parser.add_argument("--training-reset-seed", type=int)
    args = parser.parse_args()
    warmup = args.critic_warmup != "none"
    if warmup and (
        args.resume
        or min(args.warmup_steps, args.warmup_updates, args.warmup_batch_size) < 1
        or args.num_envs < 2
    ):
        parser.error(
            "Critic warmup requires a fresh run, positive budgets, and at least two environments"
        )
    if not warmup and (args.warmup_steps or args.warmup_updates):
        parser.error("Warmup budgets require --critic-warmup base or initial")
    import torch

    torch.set_num_threads(4)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a small smoke run.")
    spec = task_config(args.task, args.task_config)
    if args.reward_profile:
        spec["reward_profile"], spec["rewards"] = args.reward_profile, {}
    if args.method == "residual":
        spec.setdefault("controller", {"type": "nominal_pose"})
        spec.setdefault("residual", {"max_position_rad": 0.05, "enabled": True})
        spec["controller"].pop("residual_scale", None)
        if spec.get("reward_profile") != "minimal":
            spec["rewards"].update(residual_position=-2.0, residual_rate=-0.001)
    elif args.method == "ppo":
        spec.pop("controller", None)
        spec.pop("residual", None)
        for key in ("residual_position", "residual_rate"):
            spec["rewards"].pop(key, None)
    ppo_path = args.ppo_config
    if args.method == "residual" and ppo_path is None:
        from humanoid.config import ROOT

        ppo_path = ROOT / "configs/algorithms/ppo_residual.yaml"
    cfg = runner_config(ppo_path, seed=args.seed)
    if cfg["clip_actions"] != spec["action_clip"]:
        parser.error("Runner and task action clipping must agree")
    if args.iterations is not None:
        if args.iterations < 1:
            parser.error("iterations must be positive")
        cfg["max_iterations"] = args.iterations
    if args.resume:
        previous = json.loads((args.resume.parent / "task.json").read_text())
        if previous != spec:
            parser.error("Resume task configuration differs from checkpoint task.json")
        prior_runner = json.loads((args.resume.parent / "runner.json").read_text())
        canonical_cfg = json.loads(json.dumps(cfg))
        for key in ("actor", "critic", "algorithm", "clip_actions"):
            if prior_runner[key] != canonical_cfg[key]:
                parser.error(f"Resume runner configuration differs: {key}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.output or Path("logs") / args.task / f"seed{args.seed}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "task.json", spec)
    write_json(out / "runner.json", cfg)
    write_json(out / "system.json", system_info() | {"source_snapshot_sha256": archive_source(out)})
    write_json(
        out / "invocation.json", vars(args) | {"resume": str(args.resume), "output": str(out)}
    )
    env = None
    try:
        env = make_env(
            args.task, device=args.device, num_envs=args.num_envs, seed=args.seed, config=spec
        )
        write_json(out / "robot.json", validate_robot(env))
        runner = make_runner(env, cfg, str(out))
        if hasattr(runner, "initialization_report"):
            write_json(out / "initialization.json", runner.initialization_report)
        if args.resume:
            runner.load(str(args.resume), map_location=str(env.device))
        from algorithms.value_anchor import pretrain_value, model_digest

        initial_hashes = {
            "actor": model_digest(runner.alg.actor),
            "critic": model_digest(runner.alg.critic),
        }
        warm_seconds = 0.0
        if warmup:
            start = time.perf_counter()
            pretrain_value(
                runner,
                mode=args.critic_warmup,
                steps=args.warmup_steps,
                updates=args.warmup_updates,
                batch_size=args.warmup_batch_size,
                seed=args.warmup_seed,
                output=out,
            )
            warm_seconds = time.perf_counter() - start
        if args.training_reset_seed is not None or warmup:
            # Discard collection state; normal PPO starts with fresh behavior data.
            env.reset(
                seed=args.training_reset_seed if args.training_reset_seed is not None else args.seed
            )
        start = time.perf_counter()
        runner.learn(
            num_learning_iterations=cfg["max_iterations"],
            init_at_random_ep_len=not (bool(spec.get("objective")) or spec["task"] == "H3"),
        )
        joint_seconds = time.perf_counter() - start
        # Always save an explicit final checkpoint, including optimizer state.
        runner.save(str(out / "model_final.pt"))
        write_json(
            out / "training_accounting.json",
            {
                "initial_model_hashes": initial_hashes,
                "warmup_mode": args.critic_warmup,
                "warmup_transitions": args.warmup_steps * args.num_envs,
                "joint_transitions": cfg["max_iterations"]
                * cfg["num_steps_per_env"]
                * args.num_envs,
                "warmup_optimizer_steps": args.warmup_updates,
                "joint_optimizer_steps": cfg["max_iterations"]
                * cfg["algorithm"]["num_learning_epochs"]
                * cfg["algorithm"]["num_mini_batches"],
                "warmup_seconds": warm_seconds,
                "joint_seconds": joint_seconds,
                "fresh_ppo_data_after_warmup": True,
                "warmup_data_used_in_actor_loss": False,
            },
        )
        write_json(
            out / "status.json",
            {
                "training_completed": True,
                "additional_iterations_requested": cfg["max_iterations"],
                "convergence_claimed": False,
                "resume": str(args.resume) if args.resume else None,
            },
        )
        print(f"RUN_DIR={out.resolve()}")
    except BaseException as error:
        write_json(
            out / "status.json",
            {"training_completed": False, "error_type": type(error).__name__, "error": str(error)},
        )
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
