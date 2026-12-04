"""Sanity checks for the shared helpers. Run with `python -m pytest tests` (a few seconds).

Modeled on the CS1840 deadly-triad pset's test_triad.py: passing these means the pieces are wired up
correctly, not that the experiments are right.
"""
import itertools
import os
import random

import numpy as np
import torch
import torch.nn as nn

from buffers import ReplayBuffer
from evaluate import discounted_returns, evaluate
from utils import ENVIRONMENTS, get_base_parser, get_dims, get_run_dir, linear_schedule, make_env, set_seed


def parse(*argv):
    return get_base_parser("test").parse_args(list(argv))


# ---------------------------------------------------------------- evaluation / Q-bias
def test_discounted_returns_known_episode():
    # reward 1 on the last of three steps: G = [gamma^2, gamma, 1]
    assert np.allclose(discounted_returns([0, 0, 1], 0.9), [0.81, 0.9, 1.0])
    assert np.allclose(discounted_returns([1, 1], 0.5), [1.5, 1.0])
    assert len(discounted_returns([], 0.99)) == 0


def test_evaluate_is_reproducible():
    args = parse("--env", "seaquest")
    env, action_set = make_env(args)
    channels, n_actions = get_dims(args)
    torch.manual_seed(0)
    q_net = nn.Sequential(nn.Flatten(), nn.Linear(channels * 100, n_actions))
    seeds = [100, 101, 102]
    results = [evaluate(env, action_set, q_net, gamma=0.99, num_trajectories=3,
                        eps=0.0, episode_seeds=seeds) for _ in range(2)]
    assert results[0] == results[1]
    assert results[0]["num_episodes"] == 3
    assert "return_median" in results[0]


def test_greedy_evaluation_does_not_advance_python_rng():
    args = parse("--env", "breakout")
    env, action_set = make_env(args)
    channels, n_actions = get_dims(args)
    q_net = nn.Sequential(nn.Flatten(), nn.Linear(channels * 100, n_actions))

    random.seed(123)
    expected_next = random.random()
    random.seed(123)
    evaluate(env, action_set, q_net, gamma=0.99, num_trajectories=1,
             eps=0.0, episode_seeds=[100])
    assert random.random() == expected_next


def test_v2_evaluation_defaults():
    from dqn import get_args
    args = get_args(["--env", "breakout"])
    assert args.eval_episodes == 20
    assert args.eval_epsilon == 0.0
    assert args.eval_seed_start == 100_000


def test_cut_off_episodes_are_excluded():
    # episodes cut off after 5 steps have no complete return and contribute no states to the bias
    args = parse("--env", "breakout")
    env, action_set = make_env(args)
    channels, n_actions = get_dims(args)
    q_net = nn.Sequential(nn.Flatten(), nn.Linear(channels * 100, n_actions))
    set_seed(0, env)
    res = evaluate(env, action_set, q_net, gamma=0.99, num_trajectories=2, max_steps=5)
    assert res["num_episodes"] == 0 and res["num_states"] == 0 and np.isnan(res["q_bias"])


# ---------------------------------------------------------------- exploration schedule
def test_linear_schedule():
    assert linear_schedule(1.0, 0.05, 100, 0) == 1.0
    assert np.isclose(linear_schedule(1.0, 0.05, 100, 50), 0.525)
    assert np.isclose(linear_schedule(1.0, 0.05, 100, 100), 0.05)
    assert linear_schedule(1.0, 0.05, 100, 10_000) == 0.05  # stays at the floor


# ---------------------------------------------------------------- replay buffer
def test_buffer_wraps_around_and_samples_stored_data():
    rb = ReplayBuffer(buffer_size=4, obs_shape=(2, 10, 10))
    for i in range(6):  # 6 adds into 4 slots: transitions 0 and 1 are overwritten
        obs = np.full((2, 10, 10), i, dtype=np.uint8)
        rb.add(obs, obs + 1, action=i % 3, reward=float(i), done=(i == 5))
    assert rb.size() == 4
    assert sorted(rb.rewards.tolist()) == [2.0, 3.0, 4.0, 5.0]

    batch = rb.sample(64)
    assert batch.observations.shape == (64, 2, 10, 10)
    assert batch.actions.shape == (64, 1) and batch.actions.dtype == torch.int64
    assert batch.rewards.shape == batch.dones.shape == (64, 1)
    # each sampled transition is internally consistent: next_obs = obs + 1, reward = obs value
    assert torch.equal(batch.next_observations, batch.observations + 1)
    assert torch.equal(batch.rewards[:, 0], batch.observations[:, 0, 0, 0].float())


def test_buffer_only_samples_filled_slots():
    rb = ReplayBuffer(buffer_size=100, obs_shape=(1, 10, 10))
    for i in range(3):
        rb.add(np.zeros((1, 10, 10)), np.zeros((1, 10, 10)), 0, float(i + 1), False)
    assert set(rb.sample(200).rewards[:, 0].tolist()) <= {1.0, 2.0, 3.0}  # never an empty (0.0) slot


# ---------------------------------------------------------------- setup
def test_minimal_action_sets():
    # the action-redundancy ablation relies on these sizes (all games have 6 actions in total)
    expected = {"breakout": 3, "asterix": 5, "seaquest": 6}
    for env_name, n in expected.items():
        assert get_dims(parse("--env", env_name, "--minimal_actions"))[1] == n
        assert get_dims(parse("--env", env_name))[1] == 6


def test_balanced_breakout_aliases():
    from collections import Counter
    for n in (3, 6, 12):
        args = parse("--env", "breakout", "--alias_actions", str(n))
        _, actions = make_env(args)
        assert len(actions) == n
        assert sorted(Counter(actions).values()) == [n // 3] * 3
        assert f"breakout_aliases{n}" in get_run_dir(args)


def test_every_run_gets_its_own_directory():
    dirs = set()
    for env_name, double, dueling, minimal, seed in itertools.product(
            ENVIRONMENTS, [0, 1], [0, 1], [0, 1], range(5)):
        flags = ["--env", env_name, "--seed", str(seed)]
        flags += ["--double"] * double + ["--dueling"] * dueling + ["--minimal_actions"] * minimal
        dirs.add(get_run_dir(parse(*flags)))
    assert len(dirs) == len(ENVIRONMENTS) * 2 * 2 * 2 * 5


# ---------------------------------------------------------------- DQN variants
def test_dueling_head_mean_q_is_value():
    # Q = V + A - mean(A)  =>  the mean of Q over actions equals V
    from dqn import QNetwork
    net = QNetwork(in_channels=4, n_actions=6, dueling=True)
    x = torch.rand(8, 4, 10, 10).round()
    with torch.no_grad():
        q = net(x)
        v = net.value(net.trunk(x))[:, 0]
    assert q.shape == (8, 6)
    assert torch.allclose(q.mean(dim=1), v, atol=1e-6)


def test_vanilla_and_dueling_have_similar_size():
    from dqn import QNetwork
    count = lambda m: sum(p.numel() for p in m.parameters())
    vanilla, dueling = QNetwork(4, 6, dueling=False), QNetwork(4, 6, dueling=True)
    assert count(dueling) - count(vanilla) == 85  # only the extra V(s) output: 84 weights + 1 bias


def test_double_target_equals_vanilla_when_networks_agree():
    # if the online and target nets are identical, "online selects, target evaluates" = plain max
    from dqn import QNetwork, td_target
    net = QNetwork(4, 6)
    s2, r, d = torch.rand(16, 4, 10, 10), torch.rand(16, 1), (torch.rand(16, 1) < 0.2).float()
    assert torch.allclose(td_target(net, net, r, s2, d, 0.99, double=False),
                          td_target(net, net, r, s2, d, 0.99, double=True))


def test_double_target_never_exceeds_vanilla():
    # Q_target(s', argmax Q_online) <= max_a Q_target(s', a), so the Double target is never larger
    from dqn import QNetwork, td_target
    online, target = QNetwork(4, 6), QNetwork(4, 6)
    s2, r, d = torch.rand(64, 4, 10, 10), torch.zeros(64, 1), torch.zeros(64, 1)
    y_vanilla = td_target(online, target, r, s2, d, 0.99, double=False)
    y_double = td_target(online, target, r, s2, d, 0.99, double=True)
    assert torch.all(y_double <= y_vanilla + 1e-6)


def test_terminal_states_are_not_bootstrapped():
    from dqn import QNetwork, td_target
    net = QNetwork(4, 6)
    r = torch.tensor([[1.0], [0.5]])
    y = td_target(net, net, r, torch.rand(2, 4, 10, 10), torch.ones(2, 1), 0.99, double=True)
    assert torch.allclose(y, r.flatten())


def test_short_training_run_writes_results_and_is_reproducible(tmp_path):
    from dqn import get_args, train
    flags = ["--env", "breakout", "--double", "--dueling", "--total_timesteps", "3000", "--learning_starts", "500",
             "--eval_frequency", "1500", "--eval_episodes", "2", "--quiet"]
    rewards = []
    for out in ("a", "b"):
        run_dir = train(get_args(flags + ["--results_dir", str(tmp_path / out)]))
        for name in ("config.json", "episodes.csv", "train.csv", "eval.csv", "q_net.pt", "DONE"):
            assert os.path.exists(os.path.join(run_dir, name)), name
        rewards.append(open(os.path.join(run_dir, "episodes.csv")).read())
    assert rewards[0] == rewards[1]  # same seed -> identical training episodes


# ---------------------------------------------------------------- analysis
def test_binned_returns():
    import pandas as pd
    from make_figures import binned_returns
    episodes = pd.DataFrame({"step": [10, 20, 60, 90], "return": [1.0, 3.0, 5.0, 7.0]})
    x, y = binned_returns(episodes, total_steps=100, n_bins=4)  # windows [0,25) [25,50) [50,75) [75,100]
    assert np.allclose(x, [25, 50, 75, 100])
    assert np.allclose(y, [2.0, 2.0, 5.0, 7.0])  # the empty window repeats the previous value


def test_paired_and_factorial_effects_match_seeds():
    import pandas as pd
    from make_figures import factorial_values, paired_values
    rows = []
    values = {
        "dqn": [1.0, 3.0], "double": [2.0, 4.0],
        "dueling": [4.0, 8.0], "double_dueling": [7.0, 10.0],
    }
    for variant, aucs in values.items():
        for seed, auc in zip([3, 7], aucs):
            rows.append(dict(setting="game_full", variant=variant, seed=seed, auc=auc))
    per_seed = pd.DataFrame(rows)

    seeds, difference = paired_values(per_seed, "game_full", "double", "dqn", "auc")
    assert np.array_equal(seeds, [3, 7])
    assert np.allclose(difference, [1.0, 1.0])

    seeds, interaction = factorial_values(per_seed, "game_full", "auc")
    assert np.array_equal(seeds, [3, 7])
    assert np.allclose(interaction, [2.0, 1.0])


def test_phase_returns_cover_the_whole_curve():
    from make_figures import phase_returns
    # np.array_split handles a bin count that is not divisible by three (40 in the real analysis).
    assert np.allclose(phase_returns(np.arange(10)), [1.5, 5.0, 8.0])


def test_exact_sign_flip_pvalues_and_holm_adjustment():
    from make_figures import exact_sign_flip_pvalues, holm_adjust
    # With five same-direction effects, the smallest exact two-sided p-value is 2/32;
    # a pre-specified directional test can reach 1/32.
    two_sided, directional = exact_sign_flip_pvalues(np.ones(5), "positive")
    assert np.isclose(two_sided, 2 / 32)
    assert np.isclose(directional, 1 / 32)
    assert np.allclose(holm_adjust([0.01, 0.04]), [0.02, 0.04])


def test_grid_sizes():
    from run_grid import build_runs
    assert len(build_runs("main", "r", [])) == 60
    assert len(build_runs("actions", "r", [])) == 20
    assert len(build_runs("breakout_v2", "r", [])) == 40
    assert len(build_runs("asterix_v2", "r", [])) == 20
    assert len(build_runs("alias_pilot", "r", [])) == 20
    assert len(build_runs("alias_confirm", "r", [])) == 20
    assert not ({d for d, _ in build_runs("alias_pilot", "r", [])}
                & {d for d, _ in build_runs("alias_confirm", "r", [])})
    assert len(build_runs("alias_full", "r", [])) == 60
    assert {d for d, _ in build_runs("alias_pilot", "r", [])} <= {d for d, _ in build_runs("alias_full", "r", [])}
    dirs = [d for d, _ in build_runs("main", "r", []) + build_runs("actions", "r", [])]
    assert len(set(dirs)) == 80  # no two runs share a folder
