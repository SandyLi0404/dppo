import os
import json
import sys
import numpy as np

try:
    from collections.abc import Iterable
except ImportError:
    Iterable = (tuple, list)


def make_async(
    id,
    num_envs=1,
    asynchronous=True,
    wrappers=None,
    render=False,
    obs_dim=23,
    action_dim=7,
    env_type=None,
    max_episode_steps=None,
    # below for furniture only
    gpu_id=0,
    headless=True,
    record=False,
    normalization_path=None,
    furniture="one_leg",
    randomness="low",
    obs_steps=1,
    act_steps=8,
    sparse_reward=False,
    # below for robomimic only
    robomimic_env_cfg_path=None,
    use_image_obs=False,
    render_offscreen=False,
    reward_shaping=False,
    shape_meta=None,
    automate_asset_id=None,
    **kwargs,
):
    """Create a vectorized environment from multiple copies of an environment,
    from its id.

    Parameters
    ----------
    id : str
        The environment ID. This must be a valid ID from the registry.

    num_envs : int
        Number of copies of the environment.

    asynchronous : bool
        If `True`, wraps the environments in an :class:`AsyncVectorEnv` (which uses
        `multiprocessing`_ to run the environments in parallel). If ``False``,
        wraps the environments in a :class:`SyncVectorEnv`.

    wrappers : dictionary, optional
        Each key is a wrapper class, and each value is a dictionary of arguments

    Returns
    -------
    :class:`gym.vector.VectorEnv`
        The vectorized environment.

    Example
    -------
    >>> env = gym.vector.make('CartPole-v1', num_envs=3)
    >>> env.reset()
    array([[-0.04456399,  0.04653909,  0.01326909, -0.02099827],
           [ 0.03073904,  0.00145001, -0.03088818, -0.03131252],
           [ 0.03468829,  0.01500225,  0.01230312,  0.01825218]],
          dtype=float32)
    """
    if env_type == "aloha_isaaclab":
        from env.gym_utils.sync_vector_env import SyncVectorEnv
        # add isaac_tactile_env to path
        isaaclab_env_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "Isaacsim_tactile_env"
        )
        if os.path.isdir(isaaclab_env_dir):
            sys.path.insert(0, isaaclab_env_dir)

        # AppLauncher must be created before any omni/isaaclab/isaacsim imports
        import argparse
        from isaaclab.app import AppLauncher
        _parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(_parser)
        _launch_args = ["--enable_cameras"]
        if headless:
            _launch_args.append("--headless")
        _args = _parser.parse_args(_launch_args)
        _app_launcher = AppLauncher(_args)
        _simulation_app = _app_launcher.app

        import atexit
        atexit.register(_simulation_app.close)

        from aloha_tactile_env import AlohaTactileEnv
        from aloha_tactile_cfg import AlohaTactileEnvCfg
        from env.gym_utils.wrapper.aloha_isaaclab import AlohaIsaacLabWrapper

        def _make_isaaclab_env():
            cfg = AlohaTactileEnvCfg()
            cfg.headless = headless
            cfg.automate_asset_id = automate_asset_id or "00186"
            env = AlohaTactileEnv(cfg, simulation_app=_simulation_app)
            env = AlohaIsaacLabWrapper(
                env,
                n_obs_steps=obs_steps,
                n_action_steps=act_steps,
                max_episode_steps=max_episode_steps,
                normalization_path=normalization_path,
                shape_meta=shape_meta,
            )
            return env

        # IsaacSim must run in the main process — use SyncVectorEnv with
        # overrides to handle dict observations and match the DPPO eval agent API
        class _IsaacLabSyncVectorEnv(SyncVectorEnv):
            def reset_arg(self, options_list, **kwargs):
                observations = []
                for env, options in zip(self.envs, options_list):
                    obs = env.reset(options=options, **kwargs)
                    observations.append(obs)
                if isinstance(observations[0], np.ndarray):
                    return np.stack(observations)
                # dict obs: stack each key across envs
                return {k: np.stack([o[k] for o in observations]) for k in observations[0]}

            def reset_one_arg(self, env_ind, options=None):
                return self.envs[env_ind].reset(options=options)

            @property
            def normalizer(self):
                return self.envs[0].normalizer

            @property
            def state_history(self):
                return self.envs[0].state_history

        env_fns = [_make_isaaclab_env for _ in range(num_envs)]
        return _IsaacLabSyncVectorEnv(env_fns)


    if env_type in ("srl_rummy", "aloha"):
        import easysim_envs
        from omegaconf import OmegaConf
        from env.gym_utils.wrapper.easysim_envs_task import EasySimEnvsTaskMultiStepWrapper

        dict_config = OmegaConf.create(
            {
                "task": env_type,
                "simulator": "isaac_gym",
                "cfg": {"SIM": {"RENDER": not headless, "NUM_ENVS": num_envs}},
            }
        )
        if "easysim_envs_cfg" in kwargs:
            dict_config = OmegaConf.merge(dict_config, kwargs["easysim_envs_cfg"])
        cfg = easysim_envs.get_config_from_dict_config(dict_config)

        cfg.ENV.AUTOMATE_ASSET_ID = automate_asset_id
        cfg.ENV.RANDOMNESS = randomness
        cfg.ENV.OBSERVATION_MODALITIES = list(shape_meta.obs.keys())

        env = easysim_envs.make(cfg)

        env = EasySimEnvsTaskMultiStepWrapper(
            env,
            n_obs_steps=obs_steps,
            n_action_steps=act_steps,
            max_episode_steps=max_episode_steps,
            normalization_path=normalization_path,
            shape_meta=shape_meta,
        )

        return env

    if env_type == "furniture":
        from furniture_bench.envs.observation import DEFAULT_STATE_OBS
        from furniture_bench.envs.furniture_rl_sim_env import FurnitureRLSimEnv
        from env.gym_utils.wrapper.furniture import FurnitureRLSimEnvMultiStepWrapper

        env = FurnitureRLSimEnv(
            act_rot_repr="rot_6d",
            action_type="pos",
            april_tags=False,
            concat_robot_state=True,
            ctrl_mode="diffik",
            obs_keys=DEFAULT_STATE_OBS,
            furniture=furniture,
            gpu_id=gpu_id,
            headless=headless,
            num_envs=num_envs,
            observation_space="state",
            randomness=randomness,
            max_env_steps=max_episode_steps,
            record=record,
            pos_scalar=1,
            rot_scalar=1,
            stiffness=1_000,
            damping=200,
        )
        env = FurnitureRLSimEnvMultiStepWrapper(
            env,
            n_obs_steps=obs_steps,
            n_action_steps=act_steps,
            prev_action=False,
            reset_within_step=False,
            pass_full_observations=False,
            normalization_path=normalization_path,
            sparse_reward=sparse_reward,
        )
        return env

    # avoid import error due incompatible gym versions
    from gym import spaces
    from env.gym_utils.async_vector_env import AsyncVectorEnv
    from env.gym_utils.sync_vector_env import SyncVectorEnv
    from env.gym_utils.wrapper import wrapper_dict

    __all__ = [
        "AsyncVectorEnv",
        "SyncVectorEnv",
        "VectorEnv",
        "VectorEnvWrapper",
        "make",
    ]

    # import the envs
    if robomimic_env_cfg_path is not None:
        import robomimic.utils.env_utils as EnvUtils
        import robomimic.utils.obs_utils as ObsUtils
    elif "avoiding" in id:
        import gym_avoiding
    else:
        import d4rl.gym_mujoco
    from gym.envs import make as make_

    def _make_env():
        if robomimic_env_cfg_path is not None:
            obs_modality_dict = {
                "low_dim": (
                    wrappers.robomimic_image.low_dim_keys
                    if "robomimic_image" in wrappers
                    else wrappers.robomimic_lowdim.low_dim_keys
                ),
                "rgb": (
                    wrappers.robomimic_image.image_keys
                    if "robomimic_image" in wrappers
                    else None
                ),
            }
            if obs_modality_dict["rgb"] is None:
                obs_modality_dict.pop("rgb")
            ObsUtils.initialize_obs_modality_mapping_from_dict(obs_modality_dict)
            if render_offscreen or use_image_obs:
                os.environ["MUJOCO_GL"] = "egl"
            with open(robomimic_env_cfg_path, "r") as f:
                env_meta = json.load(f)
            env_meta["reward_shaping"] = reward_shaping
            env = EnvUtils.create_env_from_metadata(
                env_meta=env_meta,
                render=render,
                # only way to not show collision geometry is to enable render_offscreen, which uses a lot of RAM.
                render_offscreen=render_offscreen,
                use_image_obs=use_image_obs,
                # render_gpu_device_id=0,
            )
            # Robosuite's hard reset causes excessive memory consumption.
            # Disabled to run more envs.
            # https://github.com/ARISE-Initiative/robosuite/blob/92abf5595eddb3a845cd1093703e5a3ccd01e77e/robosuite/environments/base.py#L247-L248
            env.env.hard_reset = False
        else:  # d3il, gym
            if "kitchen" not in id:  # d4rl kitchen does not support rendering!
                kwargs["render"] = render
            env = make_(id, **kwargs)

        # add wrappers
        if wrappers is not None:
            for wrapper, args in wrappers.items():
                env = wrapper_dict[wrapper](env, **args)
        return env

    def dummy_env_fn():
        """TODO(allenzren): does this dummy env allow camera obs for other envs besides robomimic?"""
        import gym
        import numpy as np
        from env.gym_utils.wrapper.multi_step import MultiStep

        # Avoid importing or using env in the main process
        # to prevent OpenGL context issue with fork.
        # Create a fake env whose sole purpose is to provide
        # obs/action spaces and metadata.
        env = gym.Env()
        observation_space = spaces.Dict()
        if shape_meta is not None:  # rn only for images
            for key, value in shape_meta["obs"].items():
                shape = value["shape"]
                if key.endswith("rgb"):
                    min_value, max_value = -1, 1
                elif key.endswith("state"):
                    min_value, max_value = -1, 1
                else:
                    raise RuntimeError(f"Unsupported type {key}")
                observation_space[key] = spaces.Box(
                    low=min_value,
                    high=max_value,
                    shape=shape,
                    dtype=np.float32,
                )
        else:
            observation_space["state"] = gym.spaces.Box(
                -1,
                1,
                shape=(obs_dim,),
                dtype=np.float32,
            )
        env.observation_space = observation_space
        env.action_space = gym.spaces.Box(-1, 1, shape=(action_dim,), dtype=np.int64)
        env.metadata = {
            "render.modes": ["human", "rgb_array", "depth_array"],
            "video.frames_per_second": 12,
        }
        return MultiStep(env=env, n_obs_steps=wrappers.multi_step.n_obs_steps)

    env_fns = [_make_env for _ in range(num_envs)]
    return (
        AsyncVectorEnv(
            env_fns,
            dummy_env_fn=(
                dummy_env_fn if render or render_offscreen or use_image_obs else None
            ),
            delay_init="avoiding" in id,  # add delay for D3IL initialization
        )
        if asynchronous
        else SyncVectorEnv(env_fns)
    )
