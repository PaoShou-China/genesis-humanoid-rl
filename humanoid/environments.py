"""Configure GenesisLab without modifying upstream implementation files."""

from typing import Any

from humanoid.config import task_config, validate_task


def make_env_cfg(
    task: str,
    *,
    num_envs: int = 16,
    seed: int = 0,
    evaluation: bool = False,
    config: dict[str, Any] | None = None,
):
    """Build H1/H2 using the audited 29-DoF G1 factory and nominal physics."""
    from genesislab.managers import RewardTermCfg, EventTermCfg, SceneEntityCfg
    from genesislab.tasks.velocity.config.g1.env_cfgs import g1_flat_env_cfg, g1_rough_env_cfg
    import genesislab.envs.mdp as mdp

    from humanoid import rewards

    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    spec = validate_task(config, task) if config else task_config(task)
    from humanoid.task_catalog import CUSTOM_TASKS
    from humanoid import task_objectives

    if task == "H5":
        task_objectives.require_motion(spec)
    factory = g1_rough_env_cfg if spec.get("terrain", "flat") != "flat" else g1_flat_env_cfg
    cfg = factory(play=evaluation, num_envs=num_envs)
    if spec.get("terrain") in ("stairs", "slope"):
        from genesislab.terrains import TerrainCfg

        kind = "pyramid_stairs_terrain" if spec["terrain"] == "stairs" else "pyramid_sloped_terrain"
        parameters = (
            {"step_width": 0.4, "step_height": 0.06}
            if spec["terrain"] == "stairs"
            else {"slope": 0.15}
        )
        cfg.scene.terrain = TerrainCfg(
            n_subterrains=(1, 1),
            subterrain_size=(12.0, 12.0),
            subterrain_types=kind,
            subterrain_parameters={kind: parameters},
            randomize=False,
        )
        cfg.curriculum = {}
    if task == "H14":
        import genesis as gs
        from genesislab.entity import EntityCfg

        cfg.scene.entities["object"] = EntityCfg(
            morph=lambda: gs.morphs.Box(size=(0.25, 0.25, 0.25), pos=(0.7, 0.0, 0.125)),
            material=gs.materials.Rigid(rho=100.0),
        )
    contact = spec.get("contact", {})
    if contact:
        import genesis as gs

        for key, material_name in (("robot", "robot_friction"), ("ground", "ground_friction")):
            if material_name in contact:
                cfg.scene.entities[key].material = gs.materials.Rigid(
                    friction=contact[material_name]
                )
        for name, field in (
            ("iterations", "iterations"),
            ("tolerance", "tolerance"),
            ("constraint_timeconst_s", "constraint_timeconst"),
        ):
            if name in contact:
                setattr(cfg.sim.rigid, field, contact[name])
    sensing = spec.get("sensing", {})
    if sensing:
        lag = sensing.get("proprio_delay_steps", [0, 0])
        cfg.observations["actor"].history_length = sensing.get("history_length", 1)
        for name in ("base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            if name in cfg.observations["actor"].terms:
                term = cfg.observations["actor"].terms[name]
                term.delay_min_lag, term.delay_max_lag = lag
    cfg.seed = seed
    cfg.episode_length_s = spec["episode_length_s"]
    cfg.actions["joint_pos"].scale = spec["action_scale"]
    fixed_gains = spec.get("pd_gains", {})
    for actuator in cfg.scene.entities["robot"].actuators:
        for field, key in (("stiffness", "stiffness_scale"), ("damping", "damping_scale")):
            value = getattr(actuator, field)
            scale = fixed_gains.get(key, 1.0)
            if value is not None:
                setattr(
                    actuator,
                    field,
                    {k: v * scale for k, v in value.items()}
                    if isinstance(value, dict)
                    else value * scale,
                )
    timing = spec.get("timing", {})
    cfg.sim.dt = timing.get("physics_dt_s", 0.02)
    cfg.sim.substeps = timing.get("substeps", 2)
    cfg.decimation = round(timing.get("control_dt_s", 0.02) / cfg.sim.dt)
    if spec.get("actor_observation") == "proprioceptive":
        cfg.observations["actor"].terms.pop("base_lin_vel")
    if spec.get("actuator", {}).get("mode") in ("explicit_pd", "bam"):
        from dataclasses import asdict
        from humanoid.actuators import SampledPdCfg, BamCfg

        actuator_spec = spec["actuator"]
        actuator_type = BamCfg if actuator_spec["mode"] == "bam" else SampledPdCfg
        extras = {}
        if actuator_type is BamCfg:
            cfg.sim.rigid.batch_dofs_info = True
            extras = {
                "parameter_file": actuator_spec["parameter_file"],
                "allow_unidentified": actuator_spec.get("allow_unidentified", False),
                "physics_dt": cfg.sim.dt,
            }
        cfg.scene.entities["robot"].actuators = tuple(
            actuator_type(
                **asdict(actuator),
                **extras,
                delay_steps=tuple(actuator_spec.get("delay_steps", [0, 0])),
                no_load_speed_rad_s=actuator_spec.get("no_load_speed_rad_s"),
            )
            for actuator in cfg.scene.entities["robot"].actuators
        )
    if spec.get("actuator", {}).get("mode") == "bam":
        from genesislab.managers import ObservationTermCfg
        from humanoid.bam import critic_motor_state

        cfg.observations["critic"].terms["motor_state"] = ObservationTermCfg(
            func=critic_motor_state
        )
    # Upstream flat training includes velocity kicks. Nominal PPO must not.
    cfg.events.pop("push_robot", None)
    cfg.events.pop("randomize_friction", None)
    cfg.events.pop("randomize_base_mass", None)
    if "reset_joint_range" in spec:
        cfg.events["reset_joints"].params["position_range"] = tuple(spec["reset_joint_range"])
    for group in cfg.observations.values():
        group.enable_corruption = spec.get("observation_noise", group.enable_corruption)
    command = cfg.commands["base_velocity"]
    for key, value in spec["commands"].items():
        if key not in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
            raise ValueError(f"Unknown command field: {key}")
        setattr(command, key, tuple(value))
    if task in ("H1", "H3"):
        command.rel_standing_envs = 1.0
        cfg.rewards["standing_displacement"] = RewardTermCfg(
            func=rewards.standing_displacement,
            weight=-2.0,
        )
        cfg.rewards["joint_velocity"] = RewardTermCfg(func=rewards.joint_velocity, weight=-0.001)
    if task in CUSTOM_TASKS:
        from genesislab.managers import ObservationTermCfg

        for group in cfg.observations.values():
            group.terms["task_goal"] = ObservationTermCfg(func=task_objectives.goal_observation)
        command.rel_standing_envs = 1.0
        cfg.rewards["task_objective"] = RewardTermCfg(
            func=task_objectives.objective_reward, weight=5.0
        )
        for key in ("track_lin_vel_xy", "track_ang_vel_z", "feet_air_time", "joint_deviation"):
            cfg.rewards[key].weight = 0.0
        if task in ("H8", "H10", "H11"):
            cfg.rewards.pop("base_height", None)
        if task == "H10":
            cfg.terminations.pop("base_too_low", None)
            cfg.terminations.pop("bad_orientation", None)
            cfg.rewards["flat_orientation"].weight = -0.2
    if spec.get("residual") is not None:
        cfg.rewards["residual_position"] = RewardTermCfg(func=rewards.residual_position, weight=0.0)
        cfg.rewards["residual_rate"] = RewardTermCfg(func=rewards.residual_rate, weight=0.0)
    if spec.get("reward_profile") == "survival":
        cfg.rewards["alive"] = RewardTermCfg(func=rewards.alive, weight=2.0)
        cfg.rewards["fall"] = RewardTermCfg(func=rewards.fall, weight=-50.0)
    if spec.get("reward_profile") == "soft_safety":
        cfg.rewards["joint_limits"] = RewardTermCfg(func=rewards.joint_limits, weight=-2.0)
    dr = spec.get("randomization", {})
    if dr:
        cfg.sim.rigid.batch_links_info = True
        cfg.sim.rigid.batch_dofs_info = True
    if "friction_ratio" in dr:
        cfg.events["dr_friction"] = EventTermCfg(
            func=mdp.randomize_friction,
            mode="startup",
            params={"friction_ratio_range": tuple(dr["friction_ratio"])},
        )
    if "torso_mass_shift_kg" in dr:
        cfg.events["dr_mass"] = EventTermCfg(
            func=mdp.randomize_body_mass,
            mode="startup",
            params={
                "mass_shift_range": tuple(dr["torso_mass_shift_kg"]),
                "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
            },
        )
    gain_params = {}
    for source, target in (
        ("stiffness_scale", "stiffness_scale_range"),
        ("damping_scale", "damping_scale_range"),
    ):
        if source in dr:
            gain_params[target] = tuple(dr[source])
    if gain_params:
        cfg.events["dr_gains"] = EventTermCfg(
            func=mdp.randomize_joint_gains, mode="startup", params=gain_params
        )
    if spec.get("reward_profile") == "minimal":
        from humanoid.minimal_rewards import terms

        cfg.rewards = terms()
    for key, weight in spec["rewards"].items():
        if key not in cfg.rewards:
            raise ValueError(f"Unknown reward term: {key}")
        cfg.rewards[key].weight = float(weight)
    if evaluation:
        cfg.auto_reset = False  # Keep terminal state available to evaluation.
        for group in cfg.observations.values():
            group.enable_corruption = False
    return cfg


def make_env(
    task: str, *, device: str = "cpu", video: bool = False, show_viewer: bool = False, **kwargs
):
    """Instantiate actual Genesis physics; there is no mock simulator fallback."""
    from humanoid.runtime import BenchmarkEnv
    import torch

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; choose --device cpu explicitly")
        if device not in ("cuda", "cuda:0"):
            raise ValueError("Select a physical GPU with CUDA_VISIBLE_DEVICES, then use cuda:0")

    spec = kwargs.pop("config", None) or task_config(task)
    return BenchmarkEnv(
        make_env_cfg(task, config=spec, **kwargs),
        spec=spec,
        device=device,
        show_viewer=show_viewer,
        render_mode="rgb_array" if video else None,
    )
