"""World-frame force pulses on the torso, applied at every control step."""

import torch


def sample_push_plan(env, env_ids):
    """Training distribution; test studies replace it with a sealed case bank."""
    spec = env.benchmark_spec.get("push_distribution")
    if not spec:
        return
    if getattr(env, "push_plan", None) is None:
        env.push_plan = {
            "start_step": torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
            "duration_steps": torch.ones(env.num_envs, dtype=torch.long, device=env.device),
            "force_n": torch.zeros(env.num_envs, 3, device=env.device),
        }
    n = len(env_ids)
    low, high = [round(v / env.step_dt) for v in spec["start_range_s"]]
    env.push_plan["start_step"][env_ids] = torch.randint(low, high + 1, (n,), device=env.device)
    env.push_plan["duration_steps"][env_ids] = round(spec["duration_s"] / env.step_dt)
    if "scenarios" in spec:
        scenarios = spec["scenarios"]
        weights = torch.tensor([s["probability"] for s in scenarios], device=env.device)
        indices = torch.multinomial(weights, n, replacement=True)
        forces = torch.tensor([s["force_n"] for s in scenarios], device=env.device)
        env.push_plan["force_n"][env_ids] = forces[indices]
        return
    ramp = spec.get("curriculum_steps", 0)
    factor = min(1.0, 0.25 + 0.75 * env.common_step_counter / ramp) if ramp else 1.0
    magnitude = torch.empty(n, device=env.device).uniform_(*spec["force_range_n"]) * factor
    angle = torch.rand(n, device=env.device) * (2 * torch.pi)
    env.push_plan["force_n"][env_ids, 0] = magnitude * angle.cos()
    env.push_plan["force_n"][env_ids, 1] = magnitude * angle.sin()
    env.push_plan["force_n"][env_ids, 2] = 0


def apply_push(env, spec):
    """Apply newtons at torso COM; return actual requested force per environment."""
    force = torch.zeros(env.num_envs, 3, device=env.device)
    plan = getattr(env, "push_plan", None)
    if plan is not None:
        active = (env.episode_length_buf >= plan["start_step"]) & (
            env.episode_length_buf < plan["start_step"] + plan["duration_steps"]
        )
        force[active] = plan["force_n"][active]
    elif spec:
        start, duration = (round(spec[k] / env.step_dt) for k in ("start_s", "duration_s"))
        if duration < 1 or any(
            abs(spec[k] / env.step_dt - round(spec[k] / env.step_dt)) > 1e-5
            for k in ("start_s", "duration_s")
        ):
            raise ValueError("Push timing must be an integer multiple of the control period")
        active = (env.episode_length_buf >= start) & (env.episode_length_buf < start + duration)
        force[active] = torch.tensor(spec["force_n"], device=env.device)
    if spec or plan is not None:
        entity = env.scene["robot"].gs_entity
        link = entity.get_link("torso_link")
        # Genesis exposes link forces on its native rigid solver, not the entity wrapper.
        entity.solver.apply_links_external_force(force[:, None, :], [link.idx], ref="link_com")
    return force
