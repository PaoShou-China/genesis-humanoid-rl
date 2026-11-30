"""Critic-only initialization for residual PPO, with no off-policy actor updates.

Collection is separate from RSL-RL rollout storage. Continuing-task cutoffs use
actual pre-reset observations and a frozen initial critic for bootstrapping.
The targets are bootstrapped returns, not exact Monte Carlo values at timeouts.
"""

import hashlib

import torch
from tensordict import TensorDict


def model_digest(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(f"{key}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def bootstrapped_returns(
    rewards, terminated, truncated, next_values, gamma, *, finite_horizon=False
):
    """Never propagate rewards across resets; true termination takes precedence."""
    if rewards.ndim != 2 or any(
        v.shape != rewards.shape for v in (terminated, truncated, next_values)
    ):
        raise ValueError("Return inputs must have matching [time, environment] shapes")
    if (
        not 0 <= gamma <= 1
        or not torch.isfinite(rewards).all()
        or not torch.isfinite(next_values).all()
    ):
        raise ValueError("Invalid rewards, bootstrap values or discount")
    if terminated.dtype != torch.bool or truncated.dtype != torch.bool or len(rewards) < 1:
        raise ValueError("Termination flags must be boolean and trajectories nonempty")
    targets = torch.empty_like(rewards)
    carry = next_values[-1]
    for t in reversed(range(len(rewards))):
        boundary = terminated[t] | truncated[t]
        continuation = torch.where(boundary, next_values[t], carry)
        terminal = terminated[t] | (truncated[t] & finite_horizon)
        continuation = torch.where(terminal, torch.zeros_like(continuation), continuation)
        carry = rewards[t] + gamma * continuation
        targets[t] = carry
    return targets


def _metrics(model, observations, targets, mask):
    with torch.no_grad():
        prediction = model(observations[mask]).flatten()
        error = prediction - targets[mask]
        return {
            "mse": float(error.square().mean()),
            "bias": float(error.mean()),
            "samples": int(mask.sum()),
        }


def fit_value(
    model,
    observations,
    targets,
    *,
    updates,
    batch_size,
    learning_rate,
    max_grad_norm,
    seed,
    validation_mask,
):
    """Fit a feedforward value model using an isolated optimizer and fixed targets."""
    if updates < 1 or batch_size < 1 or learning_rate <= 0 or max_grad_norm <= 0:
        raise ValueError("Positive optimization settings required")
    if validation_mask.dtype != torch.bool or validation_mask.shape != targets.shape:
        raise ValueError("Validation mask must match flattened targets")
    if not validation_mask.any() or validation_mask.all():
        raise ValueError("Disjoint nonempty train and validation partitions required")
    if not torch.isfinite(targets).all():
        raise ValueError("Non-finite value targets")
    train_mask = ~validation_mask
    before = {
        "train": _metrics(model, observations, targets, train_mask),
        "validation": _metrics(model, observations, targets, validation_mask),
    }
    indices = train_mask.nonzero().flatten()
    generator = torch.Generator(device=targets.device).manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    for _ in range(updates):
        selected = indices[
            torch.randint(len(indices), (batch_size,), device=indices.device, generator=generator)
        ]
        prediction = model(observations[selected]).flatten()
        loss = (prediction - targets[selected]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite critic pretraining loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_grad_norm, error_if_nonfinite=True
        )
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite critic pretraining gradient")
        optimizer.step()
        losses.append(float(loss.detach()))
    # Do not leave warmup gradients on parameters owned by the PPO optimizer.
    optimizer.zero_grad(set_to_none=True)
    after = {
        "train": _metrics(model, observations, targets, train_mask),
        "validation": _metrics(model, observations, targets, validation_mask),
    }
    return {
        "before": before,
        "after": after,
        "optimizer_steps": updates,
        "batch_size": batch_size,
        "sampled_training_rows": updates * batch_size,
        "losses": losses,
        "ppo_optimizer_used": False,
    }


@torch.no_grad()
def collect_value_data(runner, *, mode, steps, seed):
    """Manual-reset collection exposes real terminal observations for bootstrap.

    Only critic observation groups are retained. There are no policy likelihoods
    in this dataset, and PPO's rollout storage must remain empty.
    """
    env, alg = runner.env.unwrapped, runner.alg
    if mode not in ("base", "initial") or steps < 1 or env.num_envs < 2:
        raise ValueError("Use base/initial, positive steps, and at least two environments")
    if alg.actor.is_recurrent or alg.critic.is_recurrent or alg.rnd or alg.symmetry:
        raise ValueError("Value anchoring currently supports plain feedforward PPO only")
    if env.benchmark_spec.get("sensing"):
        raise ValueError(
            "Manual-reset value collection does not support sensor delay/history profiles"
        )
    if env.benchmark_spec.get("push_distribution", {}).get("curriculum_steps", 0):
        raise ValueError(
            "Disable the push curriculum before collecting a fixed-policy value anchor"
        )
    if mode == "base" and not env.benchmark_spec.get("residual", {}).get("enabled", False):
        raise ValueError("Base-policy collection requires an enabled residual controller")
    if alg.storage.step != 0:
        raise ValueError("PPO rollout storage must be empty before critic pretraining")
    actor_parameters = {id(p) for p in alg.actor.parameters()}
    if actor_parameters & {id(p) for p in alg.critic.parameters()}:
        raise ValueError("Actor and critic parameters must be separate")
    auto_reset = env.cfg.auto_reset
    counter = env.common_step_counter
    actor_mode, critic_mode = alg.actor.training, alg.critic.training
    collected, rewards, terms, truncs, bootstraps = [], [], [], [], []
    residual_squares, residual_count = 0.0, 0
    complete_episodes = 0
    try:
        env.cfg.auto_reset = False
        alg.actor.eval()
        alg.critic.eval()
        raw_obs, _ = env.reset(seed=seed)
        obs = TensorDict(raw_obs, batch_size=[env.num_envs])
        for _ in range(steps):
            collected.append(
                TensorDict(
                    {key: obs[key].detach().clone() for key in alg.critic.obs_groups},
                    batch_size=[env.num_envs],
                )
            )
            action = (
                torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
                if mode == "base"
                else alg.actor(obs, stochastic_output=True)
            )
            clip = getattr(runner.env, "clip_actions", None)
            if clip is not None:
                action = action.clamp(-clip, clip)
            raw_next, reward, terminated, truncated, _ = env.step(action)
            terminal_obs = TensorDict(raw_next, batch_size=[env.num_envs])
            # This forward happens before reset and before any critic optimization.
            bootstraps.append(alg.critic(terminal_obs).flatten().detach().clone())
            rewards.append(reward.detach().clone())
            terms.append(terminated.detach().clone().bool())
            truncs.append(truncated.detach().clone().bool())
            correction = env.last_projection.residual_action
            if correction is not None:
                rad = correction * env.benchmark_spec["action_scale"]
                residual_squares += float(rad.square().sum())
                residual_count += rad.numel()
            done = terminated | truncated
            complete_episodes += int(done.sum())
            if done.any():
                # Reset only finished slots; the next observation is for behavior,
                # never used as a terminal bootstrap for the preceding episode.
                raw_next, _ = env.reset(env_ids=done.nonzero().flatten())
            obs = TensorDict(raw_next, batch_size=[env.num_envs])
        rewards, terms, truncs, bootstraps = [
            torch.stack(v) for v in (rewards, terms, truncs, bootstraps)
        ]
        targets = bootstrapped_returns(
            rewards, terms, truncs, bootstraps, alg.gamma, finite_horizon=env.cfg.is_finite_horizon
        )
        observations = torch.stack(collected).reshape(-1)
        # Whole slots, including every episode in a slot, stay in one partition.
        validation_slots = max(1, env.num_envs // 4)
        validation_mask = (
            torch.arange(env.num_envs, device=env.device) >= env.num_envs - validation_slots
        )
        validation_mask = validation_mask.expand(steps, -1).reshape(-1).clone()
        return {
            "observations": observations,
            "targets": targets.reshape(-1),
            "validation_mask": validation_mask,
            "rewards": rewards,
            "terminated": terms,
            "truncated": truncs,
            "next_values": bootstraps,
            "metadata": {
                "mode": mode,
                "seed": seed,
                "vector_steps": steps,
                "transitions": steps * env.num_envs,
                "complete_episodes": complete_episodes,
                "true_terminations": int(terms.sum()),
                "time_truncations": int(truncs.sum()),
                "finite_horizon": env.cfg.is_finite_horizon,
                "target_type": "discounted returns with frozen-initial-critic bootstrap at continuing cutoffs",
                "residual_rms_rad": (residual_squares / max(1, residual_count)) ** 0.5,
                "policy_log_probabilities_stored": False,
                "validation_split": "whole environment slots",
            },
        }
    finally:
        env.cfg.auto_reset = auto_reset
        env.common_step_counter = counter
        alg.actor.train(actor_mode)
        alg.critic.train(critic_mode)
        env.reset(seed=seed)


def pretrain_value(runner, *, mode, steps, updates, batch_size, seed, output):
    """Warm the critic, verify actor preservation and save traceable targets."""
    from humanoid.provenance import write_json

    alg = runner.alg
    actor_before = model_digest(alg.actor)
    critic_before = model_digest(alg.critic)
    data = collect_value_data(runner, mode=mode, steps=steps, seed=seed)
    fit = fit_value(
        alg.critic,
        data["observations"],
        data["targets"],
        updates=updates,
        batch_size=batch_size,
        learning_rate=alg.learning_rate,
        max_grad_norm=alg.max_grad_norm,
        seed=seed + 1,
        validation_mask=data["validation_mask"],
    )
    report = data["metadata"] | {
        "fit": fit,
        "actor_before_sha256": actor_before,
        "actor_after_sha256": model_digest(alg.actor),
        "critic_before_sha256": critic_before,
        "critic_after_sha256": model_digest(alg.critic),
        "ppo_storage_steps": alg.storage.step,
        "ppo_optimizer_state_entries": len(alg.optimizer.state),
        "automatic_default_enabled": False,
    }
    if report["actor_after_sha256"] != actor_before or alg.storage.step != 0 or alg.optimizer.state:
        raise RuntimeError("Critic pretraining modified actor, PPO storage or PPO optimizer")
    torch.save(data, output / "value_anchor_data.pt")
    write_json(output / "value_anchor.json", report)
    return report


def matched_budget(
    total_iterations, warmup_iterations, *, rollout_steps, num_envs, epochs, minibatches
):
    """Match environment transitions and optimizer-step counts, not actor updates/FLOPs."""
    values = (total_iterations, warmup_iterations, rollout_steps, num_envs, epochs, minibatches)
    if (
        any(type(v) is not int for v in values)
        or min(values) < 1
        or warmup_iterations >= total_iterations
    ):
        raise ValueError("Positive budgets with warmup_iterations < total_iterations required")
    return {
        "baseline_joint_iterations": total_iterations,
        "warm_joint_iterations": total_iterations - warmup_iterations,
        "warm_vector_steps": warmup_iterations * rollout_steps,
        "warm_optimizer_steps": warmup_iterations * epochs * minibatches,
        "warm_batch_size": max(1, rollout_steps * num_envs // minibatches),
        "total_training_transitions": total_iterations * rollout_steps * num_envs,
        "total_optimizer_steps": total_iterations * epochs * minibatches,
        "actor_update_counts_matched": False,
        "flops_matched": False,
    }
