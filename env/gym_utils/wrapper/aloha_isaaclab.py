import gym
import numpy as np
import torch
from collections import deque
from env.gym_utils.furniture_normalizer import LinearNormalizer
import logging
log = logging.getLogger(__name__)

def stack_last_n_obs(all_obs, n_steps):
    """Stack last n observations with padding."""
    all_obs = list(all_obs)
    result = {}
    for key in all_obs[-1]:
        val = all_obs[-1][key]
        stacked = np.zeros((n_steps,) + val.shape, dtype=val.dtype)
        start_idx = max(0, n_steps - len(all_obs))
        for i, obs in enumerate(all_obs[-min(n_steps, len(all_obs)):]):
            stacked[start_idx + i] = obs[key]
        # pad early steps with first available obs
        if start_idx > 0:
            stacked[:start_idx] = stacked[start_idx]
        result[key] = stacked
    return result


class AlohaIsaacLabWrapper(gym.Env):
    """Wraps AlohaTactileEnv for DPPO training.
    Handles:
    - Observation history stacking (n_obs_steps)
    - Action chunk execution (n_action_steps)
    - Normalization / denormalization via LinearNormalizer
    - Episode step counting and truncation
    """

    def __init__(
        self,
        env,
        n_obs_steps=1,
        n_action_steps=1,
        max_episode_steps=None,
        normalization_path=None,
        shape_meta=None,
    ):
        self.env = env
        self.max_episode_steps = max_episode_steps
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.shape_meta = shape_meta

        # set up observation and action spaces
        obs_spaces = {}
        for key, meta in shape_meta.obs.items():
            shape = tuple(meta.shape)
            obs_spaces[key] = gym.spaces.Box(
                low=-1.0, high=1.0, shape=(n_obs_steps,) + shape, dtype=np.float32
            )
        self.observation_space = gym.spaces.Dict(obs_spaces)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(n_action_steps, 16), dtype=np.float32
        )

        # normalization to [-1, 1]
        self.normalizer = LinearNormalizer()
        if normalization_path is not None:
            self.normalizer.load_state_dict(
                torch.load(normalization_path, map_location="cpu", weights_only=True)
            )
            log.info(f"Loaded normalization from {normalization_path}")
        self.normalize = normalization_path is not None
        self.state_history = []
        self.env_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs_list = [obs] * self.n_obs_steps
        # keep a history of the last n_obs_steps observations
        self.obs_history = deque(obs_list, maxlen=max(self.n_obs_steps + 1, self.n_action_steps))
        stacked = stack_last_n_obs(self.obs_history, self.n_obs_steps)
        nobs = self._process_obs(stacked) # normalize and format obs for DPPO
        self.env_steps = 0
        return nobs

    def step(self, action: np.ndarray):
        """
        action: (n_action_steps, action_dim) — normalized [-1, 1]
        Executes n_action_steps steps, returns stacked obs.
        """
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        # denormalize action from [-1, 1] to env's action space
        action_t = torch.tensor(action)
        action_t = self.normalizer(action_t, "actions", forward=False)
        action_np = action_t.numpy()

        # execute action chunk
        total_reward = 0.0
        for i in range(self.n_action_steps):
            act_i = action_np[i] if action_np.ndim == 2 else action_np
            obs, reward, terminated, truncated, info = self.env.step(act_i)
            self.obs_history.append(obs)
            total_reward += reward
            self.env_steps += 1

        # check truncation due to max_episode_steps
        terminated = False
        truncated = self.max_episode_steps is not None and self.env_steps >= self.max_episode_steps
        stacked = stack_last_n_obs(self.obs_history, self.n_obs_steps)
        nobs = self._process_obs(stacked)

        return nobs, total_reward, terminated, truncated, info

    def _process_obs(self, obs: dict) -> dict:
        """Process and normalize observations. 
        Mirrors EasySimEnvsTaskMultiStepWrapper.process_obs
        """
        nobs = {}

        if "state" in self.shape_meta.obs:
            state = torch.tensor(obs["state"], dtype=torch.float32)  # (n_obs_steps, state_dim)
            # accumulate raw states for normalizer fitting (mirrors vt-refine)
            if (
                len(self.normalizer.stats.states.max) == 0
                and len(self.normalizer.stats.states.min) == 0
            ):
                self.state_history.append(state.unsqueeze(0))  # (1, n_obs_steps, state_dim)
            # normalize to [-1, 1] if stats are available
            if (
                len(self.normalizer.stats.states.max) > 0
                and len(self.normalizer.stats.states.min) > 0
                and len(self.normalizer.stats.states.max) == self.shape_meta.obs.state.shape[0]
            ):
                state = self.normalizer(state, "states", forward=True)
                state = torch.clamp(state, -1.0, 1.0)
            nobs["state"] = state.numpy()

        if "point_cloud" in self.shape_meta.obs:
            pc = obs["point_cloud"]  # (n_obs_steps, 512, 3)
            if pc.ndim == 3:
                pc = pc.transpose(0, 2, 1)
            nobs["point_cloud"] = pc

        if "tactile_points" in self.shape_meta.obs:
            tp = obs["tactile_points"]
            if tp.ndim == 3:
                tp = tp.transpose(0, 2, 1)
            nobs["tactile_points"] = tp

        return nobs

    def close(self):
        self.env.close()

    @property
    def device(self):
        return "cpu"