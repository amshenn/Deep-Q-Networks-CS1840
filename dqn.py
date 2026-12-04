"""DQN on MinAtar with two independent flags:
    --double   Double DQN target (van Hasselt et al., 2016)
    --dueling  Dueling network head (Wang et al., 2016)

Based on CleanRL's dqn.py (https://github.com/vwxyzjn/cleanrl, MIT License, Copyright (c) 2019
CleanRL developers) as adapted for MinAtar in the CS1840 DQN pset: same network, same TD update and
training loop, and the same MinAtar hyperparameters. Changes for this project:
  - the dueling head and the Double DQN target (the only differences between the four variants)
  - argument parsing, seeding and run folders come from utils.py; results are written to CSV files
    (instead of TensorBoard) so they are easy to aggregate over seeds
  - periodic evaluation with evaluate.py, which also measures value-overestimation bias

Example:  python dqn.py --env breakout --double --dueling --seed 0
"""
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from buffers import ReplayBuffer
from evaluate import evaluate
from utils import (get_base_parser, get_dims, get_model_path, get_obs, get_run_dir, linear_schedule,
                   make_env, print_args, save_config, set_seed, variant_name)


# ---------------------------------------------------------------- network
class QNetwork(nn.Module):
    """The pset's network: flatten the 10x10xC grid, then 120 -> 84 hidden units.

    With dueling=False the last layer outputs Q(s, .) directly (vanilla DQN).
    With dueling=True the last layer is split into a state value V(s) and advantages A(s, .),
    combined as Q(s, a) = V(s) + A(s, a) - mean_a' A(s, a'). Subtracting the mean makes V and A
    identifiable (otherwise any constant could move between them). Both versions share the same
    hidden layers and have almost the same number of parameters.
    """

    def __init__(self, in_channels: int, n_actions: int, dueling: bool = False):
        super().__init__()
        self.dueling = dueling
        self.trunk = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * 10 * 10, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
        )
        if dueling:
            self.value = nn.Linear(84, 1)
            self.advantage = nn.Linear(84, n_actions)
        else:
            self.q = nn.Linear(84, n_actions)

    def forward(self, x):
        h = self.trunk(x.float())  # MinAtar observations are 0/1 grids
        if self.dueling:
            a = self.advantage(h)
            return self.value(h) + a - a.mean(dim=1, keepdim=True)
        return self.q(h)


# ---------------------------------------------------------------- TD target
@torch.no_grad()
def td_target(q_network, target_network, rewards, next_obs, dones, gamma: float, double: bool):
    """y = r + gamma * (1 - done) * Q_target(s', a*).

    Vanilla DQN:  a* = argmax_a Q_target(s', a)   (the target net both selects and evaluates)
    Double DQN:   a* = argmax_a Q_online(s', a)   (the online net selects, the target net evaluates)

    Taking a max over noisy estimates is biased upward (E[max] >= max E). Double DQN decouples
    which action is chosen from how it is scored, which reduces that overestimation.
    """
    if double:
        best_actions = q_network(next_obs).argmax(dim=1, keepdim=True)
        next_q = target_network(next_obs).gather(1, best_actions).squeeze(1)
    else:
        next_q = target_network(next_obs).max(dim=1).values
    return rewards.flatten() + gamma * next_q * (1 - dones.flatten())


# ---------------------------------------------------------------- training
def train(args):
    run_dir = get_run_dir(args)
    channels, n_actions = get_dims(args)
    save_config(args, n_actions=n_actions)

    env, action_set = make_env(args)
    eval_env, _ = make_env(args)
    set_seed(args.seed, env, eval_env)
    torch.set_num_threads(args.threads)

    q_network = QNetwork(channels, n_actions, args.dueling)
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)
    target_network = QNetwork(channels, n_actions, args.dueling)
    target_network.load_state_dict(q_network.state_dict())
    rb = ReplayBuffer(args.buffer_size, (channels, 10, 10))

    # CSV logs: one row per finished training episode, per 1k steps of training stats, per evaluation
    files = {name: open(os.path.join(run_dir, f"{name}.csv"), "w", newline="") for name in ("episodes", "train", "eval")}
    logs = {name: csv.writer(f) for name, f in files.items()}
    logs["episodes"].writerow(["step", "return", "length"])
    logs["train"].writerow(["step", "td_loss", "q_values", "epsilon", "sps"])
    eval_keys = ["return_mean", "return_median", "return_std", "length_mean", "num_episodes",
                 "q_mean", "mc_mean", "q_bias", "num_states"]
    logs["eval"].writerow(["step"] + eval_keys)
    eval_episode_seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes))

    start_time = time.time()
    env.reset()
    obs = get_obs(env)
    episode_return, episode_length = 0.0, 0
    for global_step in range(args.total_timesteps):
        # epsilon-greedy action
        epsilon = linear_schedule(args.start_e, args.end_e, args.exploration_fraction * args.total_timesteps, global_step)
        if random.random() < epsilon:
            action = random.randrange(n_actions)
        else:
            with torch.no_grad():
                action = int(q_network(torch.from_numpy(obs).unsqueeze(0)).argmax(dim=1).item())

        # step the game; MinAtar has no time limit, so `done` always means a real terminal state
        reward, done = env.act(action_set[action])
        next_obs = get_obs(env)
        rb.add(obs, next_obs, action, reward, done)
        obs = next_obs
        episode_return += reward
        episode_length += 1
        if done:
            logs["episodes"].writerow([global_step, episode_return, episode_length])
            env.reset()
            obs = get_obs(env)
            episode_return, episode_length = 0.0, 0

        # learning
        if global_step > args.learning_starts:
            if global_step % args.train_frequency == 0:
                data = rb.sample(args.batch_size)
                target = td_target(q_network, target_network, data.rewards, data.next_observations, data.dones,
                                   args.gamma, args.double)
                old_val = q_network(data.observations).gather(1, data.actions).squeeze(1)
                loss = F.mse_loss(target, old_val)

                if global_step % 1000 == 0:
                    sps = int(global_step / (time.time() - start_time))
                    logs["train"].writerow([global_step, loss.item(), old_val.mean().item(), epsilon, sps])

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # update target network (hard copy, tau = 1)
            if global_step % args.target_network_frequency == 0:
                target_network.load_state_dict(q_network.state_dict())

        # periodic evaluation, including the overestimation-bias measurement
        if (global_step + 1) % args.eval_frequency == 0 or global_step + 1 == args.total_timesteps:
            res = evaluate(eval_env, action_set, q_network, args.gamma, args.eval_episodes,
                           eps=args.eval_epsilon, episode_seeds=eval_episode_seeds)
            logs["eval"].writerow([global_step + 1] + [res[k] for k in eval_keys])
            for f in files.values():
                f.flush()
            if not args.quiet:
                print(f"[{run_dir}] step {global_step + 1}: eval return mean {res['return_mean']:.2f}, "
                      f"median {res['return_median']:.2f}, "
                      f"Q bias {res['q_bias']:.3f}, {int((global_step + 1) / (time.time() - start_time))} steps/s",
                      flush=True)

    for f in files.values():
        f.close()
    torch.save(q_network.state_dict(), get_model_path(args))
    with open(os.path.join(run_dir, "DONE"), "w") as f:  # marks a finished run
        f.write(f"{time.time() - start_time:.0f} seconds\n")
    return run_dir


def get_args(argv=None):
    parser = get_base_parser("DQN / Double / Dueling / Double+Dueling on MinAtar")
    # hyperparameters: the CS1840 DQN pset's MinAtar settings
    parser.add_argument("--total_timesteps", type=int, default=1_000_000, help="environment steps per run")
    parser.add_argument("--learning_rate", type=float, default=2.5e-4)
    parser.add_argument("--buffer_size", type=int, default=100_000, help="replay memory size")
    parser.add_argument("--gamma", type=float, default=0.99, help="discount factor")
    parser.add_argument("--target_network_frequency", type=int, default=1000, help="steps between target updates")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--start_e", type=float, default=1.0, help="starting epsilon")
    parser.add_argument("--end_e", type=float, default=0.01, help="final epsilon")
    parser.add_argument("--exploration_fraction", type=float, default=0.1,
                        help="fraction of total_timesteps over which epsilon decays")
    parser.add_argument("--learning_starts", type=int, default=5000, help="steps before learning begins")
    parser.add_argument("--train_frequency", type=int, default=10, help="steps between gradient updates")
    # evaluation
    parser.add_argument("--eval_frequency", type=int, default=20_000, help="steps between evaluations")
    parser.add_argument("--eval_episodes", type=int, default=20)
    parser.add_argument("--eval_epsilon", type=float, default=0.0, help="epsilon used during evaluation")
    parser.add_argument("--eval_seed_start", type=int, default=100_000,
                        help="first seed in the fixed evaluation episode set")
    # compute
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per run (1 = run many in parallel)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = get_args()
    if not args.quiet:
        print_args(args)
    print(f"variant: {variant_name(args)}")
    train(args)
