"""
Environment wrapper for EasySim-Envs Task environments.

"""

import gym
import numpy as np
import torch
from collections import deque

from easysim_envs.tasks.task import Task
from ..furniture_normalizer import LinearNormalizer

import logging

log = logging.getLogger(__name__)


def stack_last_n_obs_dict(all_obs, n_steps):
    """Apply padding"""
    assert len(all_obs) > 0
    all_obs = list(all_obs)
    result = {
        key: torch.zeros(
            list(all_obs[-1][key].shape)[0:1]
            + [n_steps]
            + list(all_obs[-1][key].shape)[1:],
            dtype=all_obs[-1][key].dtype,
        ).to(
            all_obs[-1][key].device
        )  # add step dimension
        for key in all_obs[-1]
    }
    start_idx = -min(n_steps, len(all_obs))
    for key in all_obs[-1]:
        result[key][:, start_idx:] = torch.concatenate(
            [obs[key][:, None] for obs in all_obs[start_idx:]], dim=1
        )  # add step dimension
        if n_steps > len(all_obs):
            # pad
            result[key][:start_idx] = result[key][start_idx]
    return result


class EasySimEnvsTaskMultiStepWrapper(gym.Wrapper):
    env: Task

    def __init__(
        self,
        env: Task,
        n_obs_steps=1,
        n_action_steps=1,
        max_episode_steps=None,
        normalization_path=None,
        shape_meta=None,
    ):
        super().__init__(env)
        self.max_episode_steps = max_episode_steps
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.shape_meta = shape_meta

        # set up normalization
        self.normalize = normalization_path is not None
        self.normalizer = LinearNormalizer()
        self.normalizer.load_state_dict(
            torch.load(normalization_path, map_location=self.device, weights_only=True)
        )
        log.info(f"Loaded normalization from {normalization_path}")

        self.env_steps = torch.zeros(self.env.cfg.SIM.NUM_ENVS, dtype=torch.int, device=self.device)

    def reset(self):
        """Resets the environment."""
        obs = self.env.reset()
        obs = [obs] * self.n_obs_steps
        self.obs = deque(obs, maxlen=max(self.n_obs_steps + 1, self.n_action_steps))
        obs = stack_last_n_obs_dict(self.obs, self.n_obs_steps)
        nobs = self.process_obs(obs)

        self.env_steps[:] = 0

        return nobs

    def reset_arg(self, options_list=None):
        return self.reset()

    def step(self, action: np.ndarray):
        """
        Takes in a chunk of actions of length n_action_steps
        and steps the environment n_action_steps times
        and returns an aggregated observation, reward, and done signal
        """
        # action: (n_envs, n_action_steps, action_dim)
        action = torch.tensor(action, device=self.device)

        action = action.clamp(min=-1.0, max=+1.0)

        # Denormalize the action
        action = self.normalizer(action, "actions", forward=False)

        # Step the environment n_action_steps times
        obs, sparse_reward, info = self._inner_step(action)

        reward = sparse_reward.clone().cpu().numpy()

        # Only mark the environment as done if it times out, ignore done from inner steps
        truncated = self.env_steps >= self.max_episode_steps

        nobs = self.process_obs(obs)
        truncated: np.ndarray = truncated.squeeze().cpu().numpy()

        # since we only assign reward at the timestep where one stage is finished, and reward does not accumulate, we consider the final step of the episode as terminal
        return nobs, reward, truncated, truncated, info

    def _inner_step(self, action_chunk: torch.Tensor):
        sparse_reward = torch.zeros(action_chunk.shape[0], device=action_chunk.device)
        for i in range(self.n_action_steps):
            # The dimensions of the action_chunk are (num_envs, chunk_size, action_dim)
            obs, reward, _, info = self.env.step(action_chunk[:, i, :])
            self.obs.append(obs)

            # track raw reward
            sparse_reward += reward

            self.env_steps += 1

        obs = stack_last_n_obs_dict(self.obs, self.n_obs_steps)
        return obs, sparse_reward, info

    def process_obs(self, obs: dict) -> dict:
        nobs = {}

        if "state" in self.shape_meta.obs:
            state = obs["state"]
            if (
                len(self.normalizer.stats.states.max) == 0
                and len(self.normalizer.stats.states.min) == 0
            ):
                if not hasattr(self, "state_history"):
                    self.state_history = []
                self.state_history.append(state)
            elif (
                len(self.normalizer.stats.states.max) == self.shape_meta.obs.state.shape[0]
                and len(self.normalizer.stats.states.max) == self.shape_meta.obs.state.shape[0]
            ):
                state = self.normalizer(state, "states", forward=True)
                state = torch.clamp(state, -1.0, +1.0)
            nobs["state"] = state.cpu().numpy()

        if "joint_state" in self.shape_meta.obs:
            joint_state = obs["joint_state"]
            joint_state = self.normalizer(joint_state, "joint_states", forward=True)
            joint_state = torch.clamp(joint_state, -1.0, +1.0)
            nobs["joint_state"] = joint_state.cpu().numpy()

        if "point_cloud" in self.shape_meta.obs:
            point_cloud = obs["point_cloud"]
            point_cloud = point_cloud.transpose(2, 3)
            nobs["point_cloud"] = point_cloud.cpu().numpy()

        if "tactile_points" in self.shape_meta.obs:
            tactile_points = obs["tactile_points"]
            tactile_points = tactile_points.transpose(2, 3)
            nobs["tactile_points"] = tactile_points.cpu().numpy()

        return nobs
