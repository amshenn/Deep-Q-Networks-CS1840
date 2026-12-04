"""Evaluation: episode returns and value-overestimation bias.

Adapted from the CS1840 imitation-learning pset's test.py (collect_trajectory / evaluate).
Besides return, each trajectory also records the network's prediction Q(s, a) and the discounted
return G that actually followed, so we can measure overestimation bias = mean(Q - G)
(the measurement used in van Hasselt et al., 2016, Double DQN).
"""
import random

import numpy as np
import torch
from minatar import Environment

from utils import get_obs


def collect_trajectory(env: Environment, action_set, q_net, gamma: float, eps: float = 0.01, max_steps: int = 20_000):
    """Collect one episode, choosing the highest-Q action (random with probability eps).

    Returns a dict with the episode return and length, whether it finished (done) or hit max_steps,
    and per-state arrays of predicted Q(s, a) and realized discounted return G_t.
    """
    env.reset()
    q_preds, rewards, done = [], [], False
    while not done and len(rewards) < max_steps:
        with torch.no_grad():
            q = q_net(torch.from_numpy(get_obs(env)).float().unsqueeze(0))[0]
        # Avoid touching Python's training RNG during greedy evaluation.
        a = random.randrange(len(action_set)) if eps > 0 and random.random() < eps else int(q.argmax())
        r, done = env.act(action_set[a])
        q_preds.append(float(q[a]))
        rewards.append(r)

    return dict(ret=float(sum(rewards)), length=len(rewards), done=done,
                q_preds=np.array(q_preds), mc_returns=discounted_returns(rewards, gamma))


def discounted_returns(rewards, gamma: float) -> np.ndarray:
    """Monte Carlo return from every step of an episode: G_t = r_t + gamma * G_{t+1}, G_T = 0."""
    returns, g = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        returns[t] = g
    return returns


def evaluate(env: Environment, action_set, q_net, gamma: float, num_trajectories: int = 10,
             eps: float = 0.01, max_steps: int = 20_000, episode_seeds=None):
    """Run `num_trajectories` evaluation episodes and summarize return and Q-bias.

    If an episode is cut off at max_steps, its last states have returns that are too short (we never saw
    the rest of the episode), which would make Q look overestimated. We drop the final `horizon` states
    of such episodes, where gamma**horizon < 1%, so the missing tail is negligible for the rest.
    """
    if episode_seeds is not None and len(episode_seeds) != num_trajectories:
        raise ValueError("episode_seeds must contain one seed per evaluation trajectory")

    horizon = int(np.ceil(np.log(0.01) / np.log(gamma)))  # 459 steps for gamma = 0.99
    returns, lengths, q_all, g_all = [], [], [], []
    seeds = episode_seeds if episode_seeds is not None else [None] * num_trajectories
    for episode_seed in seeds:
        if episode_seed is not None:
            env.seed(int(episode_seed))
        traj = collect_trajectory(env, action_set, q_net, gamma, eps, max_steps)
        keep = traj["length"] if traj["done"] else max(0, traj["length"] - horizon)
        q_all.append(traj["q_preds"][:keep])
        g_all.append(traj["mc_returns"][:keep])
        if traj["done"]:
            returns.append(traj["ret"])
            lengths.append(traj["length"])

    q_all, g_all = np.concatenate(q_all), np.concatenate(g_all)
    nan = float("nan")
    return dict(
        return_mean=float(np.mean(returns)) if returns else nan,
        return_median=float(np.median(returns)) if returns else nan,
        return_std=float(np.std(returns)) if returns else nan,
        length_mean=float(np.mean(lengths)) if lengths else nan,
        num_episodes=len(returns),
        q_mean=float(q_all.mean()) if len(q_all) else nan,     # what the network predicts
        mc_mean=float(g_all.mean()) if len(g_all) else nan,    # what actually happened
        q_bias=float((q_all - g_all).mean()) if len(q_all) else nan,  # > 0 means overestimation
        num_states=len(q_all),
    )
