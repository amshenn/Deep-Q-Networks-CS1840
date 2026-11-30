# Replay buffer, trimmed from CleanRL (https://github.com/vwxyzjn/cleanrl, MIT License,
# Copyright (c) 2019 CleanRL developers), file cleanrl_utils/buffers.py at commit
# fe8d8a03c41a7ef5b523e2e354bd01c363e786bb, as provided in the CS1840 DQN pset.
#
# CS1840 project: kept only ReplayBuffer and the parts of BaseBuffer it uses (RolloutBuffer
# and the multi-env / memory-optimization options are removed). Sampling logic is unchanged.
#
# Copyright notice
#
# This file contains code adapted from stable-baselines3
# (https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/buffers.py)
# licensed under the MIT License.
#
# Copyright (c) 2019-2023 Antonin Raffin, Ashley Hill, Anssi Kanervisto,
# Maximilian Ernestus, Rinu Boney, Pavan Goli, and other contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

from __future__ import annotations  # CS1840 project: lets the `X | Y` type hints work on Python < 3.10

from typing import NamedTuple

import numpy as np
import torch as th


class ReplayBufferSamples(NamedTuple):
    observations: th.Tensor
    actions: th.Tensor
    next_observations: th.Tensor
    dones: th.Tensor
    rewards: th.Tensor


class ReplayBuffer:
    """Fixed-size circular buffer of transitions (s, a, s', done, r), sampled uniformly at random.

    :param buffer_size: max number of transitions; the oldest are overwritten once full
    :param obs_shape: shape of one observation, e.g. (C, 10, 10) for MinAtar
    :param obs_dtype: stored dtype of observations (uint8 keeps MinAtar's 0/1 grids small)
    :param device: PyTorch device the sampled tensors are put on
    """

    def __init__(self, buffer_size: int, obs_shape: tuple, obs_dtype=np.uint8, device: th.device | str = "cpu"):
        self.buffer_size = buffer_size
        self.obs_shape = tuple(obs_shape)
        self.device = th.device(device)
        self.pos = 0
        self.full = False

        self.observations = np.zeros((self.buffer_size, *self.obs_shape), dtype=obs_dtype)
        self.next_observations = np.zeros((self.buffer_size, *self.obs_shape), dtype=obs_dtype)
        self.actions = np.zeros((self.buffer_size, 1), dtype=np.int64)
        self.rewards = np.zeros(self.buffer_size, dtype=np.float32)
        self.dones = np.zeros(self.buffer_size, dtype=np.float32)

    def size(self) -> int:
        """The current number of stored transitions."""
        if self.full:
            return self.buffer_size
        return self.pos

    def add(self, obs: np.ndarray, next_obs: np.ndarray, action: int, reward: float, done: bool) -> None:
        # Copy to avoid modification by reference
        self.observations[self.pos] = np.array(obs)
        self.next_observations[self.pos] = np.array(next_obs)
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def sample(self, batch_size: int) -> ReplayBufferSamples:
        """Sample `batch_size` transitions uniformly (with replacement) from what is stored."""
        upper_bound = self.buffer_size if self.full else self.pos
        batch_inds = np.random.randint(0, upper_bound, size=batch_size)
        return self._get_samples(batch_inds)

    def _get_samples(self, batch_inds: np.ndarray) -> ReplayBufferSamples:
        data = (
            self.observations[batch_inds],
            self.actions[batch_inds],
            self.next_observations[batch_inds],
            self.dones[batch_inds].reshape(-1, 1),
            self.rewards[batch_inds].reshape(-1, 1),
        )
        return ReplayBufferSamples(*tuple(map(self.to_torch, data)))

    def to_torch(self, array: np.ndarray, copy: bool = True) -> th.Tensor:
        """Convert a numpy array to a PyTorch tensor (copies the data by default)."""
        if copy:
            return th.tensor(array, device=self.device)
        return th.as_tensor(array, device=self.device)
