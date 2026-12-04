"""Shared helpers: argument parsing, seeding, run paths, and MinAtar environment setup.

Adapted from the CS1840 imitation-learning pset's utils.py / train.py
(get_base_parser, print_args, get_*_path, set_seed, get_dims).
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from minatar import Environment

ENVIRONMENTS = ["breakout", "asterix", "seaquest"]
VARIANTS = {(False, False): "dqn", (True, False): "double", (False, True): "dueling", (True, True): "double_dueling"}


# ---------------------------------------------------------------- argument parsing
def get_base_parser(description: str):
    parser = argparse.ArgumentParser(description=description)

    # experiment
    parser.add_argument("--env", choices=ENVIRONMENTS, required=True, help="MinAtar game")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--quiet", action="store_true", help="less printing")

    # the two independent algorithm flags
    parser.add_argument("--double", action="store_true", help="use the Double DQN target")
    parser.add_argument("--dueling", action="store_true", help="use the dueling network head")

    # action-space ablation
    parser.add_argument("--minimal_actions", action="store_true",
                        help="use the game's minimal action set instead of all 6 actions")
    parser.add_argument("--alias_actions", type=int, choices=[3, 6, 12],
                        help="Breakout: evenly duplicate its 3 minimal actions to this many outputs")

    # where runs are saved
    parser.add_argument("--results_dir", default="./results", help="directory containing all runs")
    return parser


def print_args(args):
    """Prints the command line arguments."""
    print("=" * 30)
    print("Running experiment with args:")
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")
    print("=" * 30)


# ---------------------------------------------------------------- run paths
def variant_name(args) -> str:
    return VARIANTS[(args.double, args.dueling)]


def get_run_dir(args) -> str:
    """results/<game>_<full|minimal>/<variant>/seed<k>  e.g. results/breakout_full/double_dueling/seed3"""
    actions = f"aliases{args.alias_actions}" if args.alias_actions else ("minimal" if args.minimal_actions else "full")
    return os.path.join(args.results_dir, f"{args.env}_{actions}", variant_name(args), f"seed{args.seed}")


def get_model_path(args) -> str:
    return os.path.join(get_run_dir(args), "q_net.pt")


def save_config(args, **extra):
    """Write every hyperparameter (plus anything in `extra`) to <run_dir>/config.json for reproducibility."""
    run_dir = get_run_dir(args)
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "config.json")
    with open(path, "w") as f:
        json.dump({**vars(args), "variant": variant_name(args), "torch_version": torch.__version__, **extra}, f, indent=2)
    return path


# ---------------------------------------------------------------- seeding
def set_seed(seed: int, *envs: Environment):
    """Sets every source of randomness: Python, NumPy, PyTorch, and each MinAtar env passed in."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for i, env in enumerate(envs):
        env.seed(seed + 10_000 * i)  # distinct streams, e.g. training env vs. evaluation env


# ---------------------------------------------------------------- exploration
def linear_schedule(start_e: float, end_e: float, duration: int, t: int) -> float:
    """Epsilon decays linearly from start_e to end_e over `duration` steps, then stays at end_e.
    From CleanRL's dqn.py (as provided in the CS1840 DQN pset)."""
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


# ---------------------------------------------------------------- environment
def make_env(args):
    """Returns (env, action_set). The agent picks an index into action_set; env.act takes action_set[index]."""
    if args.alias_actions and (args.env != "breakout" or args.minimal_actions):
        raise ValueError("--alias_actions requires Breakout without --minimal_actions")
    env = Environment(args.env)  # MinAtar defaults: sticky actions p=0.1, difficulty ramping on
    if args.alias_actions:
        base_actions = env.minimal_action_set()
        action_set = [action for action in base_actions for _ in range(args.alias_actions // len(base_actions))]
    else:
        action_set = env.minimal_action_set() if args.minimal_actions else list(range(env.num_actions()))
    return env, action_set


def get_obs(env: Environment) -> np.ndarray:
    """MinAtar state is a (10, 10, C) boolean grid; PyTorch convolutions want (C, 10, 10)."""
    return np.ascontiguousarray(env.state().transpose(2, 0, 1), dtype=np.uint8)


def get_dims(args):
    """Returns (number of input channels, number of actions) for the network."""
    env, action_set = make_env(args)
    return env.state_shape()[2], len(action_set)
