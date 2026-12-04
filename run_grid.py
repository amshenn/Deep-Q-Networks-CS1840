"""Run a grid of experiments in parallel, one CPU core per run.

Finished runs (those with a DONE file) are skipped, so an interrupted grid can be restarted with
the same command. A grid can be split across machines with --shard.

  python run_grid.py --grid main --dry-run                    # list the runs only
  python run_grid.py --grid main --workers 8                  # run them on this machine
  python run_grid.py --grid main --workers 8 --shard 0/3      # machine 0 of 3 (others use 1/3, 2/3)

Any extra options are passed through to dqn.py, e.g. --total_timesteps 1000000.
"""
from __future__ import annotations  # type hints work on older Pythons

import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

VARIANTS = {"dqn": [], "double": ["--double"], "dueling": ["--dueling"], "double_dueling": ["--double", "--dueling"]}
GRIDS = {
    # 4 variants x 3 games x 5 seeds, all 6 actions = 60 runs
    "main": dict(games=["breakout", "asterix", "seaquest"], variants=list(VARIANTS), minimal=False, seeds=range(5)),
    # action-redundancy ablation: Breakout with its 3 minimal actions (the full-action runs come from "main") = 20 runs
    "actions": dict(games=["breakout"], variants=list(VARIANTS), minimal=True, seeds=range(5)),
    # pilot: every variant on Breakout, plus vanilla DQN on the other two games = 6 runs
    "pilot": dict(games=["breakout"], variants=list(VARIANTS), minimal=False, seeds=[0],
                  extra=[("asterix", "dqn"), ("seaquest", "dqn")]),
    # Version 2 Breakout replication: 4 variants x 10 seeds, all 6 actions = 40 runs
    "breakout_v2": dict(games=["breakout"], variants=list(VARIANTS), minimal=False, seeds=range(10)),
    # Focused v2 Asterix comparison against the matching Breakout seeds
    "asterix_v2": dict(games=["asterix"], variants=["dqn", "dueling"], minimal=False, seeds=range(10)),
    "alias_pilot": dict(games=["breakout"], variants=["dqn", "dueling"], minimal=False,
                        seeds=range(5), alias_actions=[3, 12]),
    "alias_confirm": dict(games=["breakout"], variants=["dqn", "dueling"], minimal=False,
                          seeds=range(5, 10), alias_actions=[3, 12]),
    "alias_full": dict(games=["breakout"], variants=["dqn", "dueling"], minimal=False,
                       seeds=range(10), alias_actions=[3, 6, 12]),
}


def build_runs(grid: str, results_dir: str, passthrough: list[str]):
    g = GRIDS[grid]
    combos = list(itertools.product(g["seeds"], g["games"], g["variants"], g.get("alias_actions", [None])))
    combos += [(seed, game, v, None) for seed in g["seeds"] for game, v in g.get("extra", [])]
    runs = []
    for seed, game, v, alias_actions in combos:
        tag = f"aliases{alias_actions}" if alias_actions else ("minimal" if g["minimal"] else "full")
        run_dir = os.path.join(results_dir, f"{game}_{tag}", v, f"seed{seed}")
        cmd = [sys.executable, "dqn.py", "--env", game, "--seed", str(seed), "--results_dir", results_dir, "--quiet",
               *VARIANTS[v], *(["--minimal_actions"] if g["minimal"] else []),
               *(["--alias_actions", str(alias_actions)] if alias_actions else []), *passthrough]
        runs.append((run_dir, cmd))
    return runs


def launch(run):
    run_dir, cmd = run
    os.makedirs(run_dir, exist_ok=True)
    start = time.time()
    # one math-library thread per run, so N parallel runs don't fight over the cores
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with open(os.path.join(run_dir, "log.txt"), "w") as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    status = "ok  " if code == 0 else f"FAILED (exit {code}, see log.txt)"
    print(f"{status} {run_dir}  [{(time.time() - start) / 60:.1f} min]", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", choices=GRIDS, required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="runs at once (default: all cores)")
    parser.add_argument("--shard", default="0/1", help="i/n: this machine runs every n-th run, starting at i")
    parser.add_argument("--results_dir", default="./results")
    parser.add_argument("--dry-run", action="store_true", help="list the runs without starting them")
    args, passthrough = parser.parse_known_args()

    i, n = map(int, args.shard.split("/"))
    runs = build_runs(args.grid, args.results_dir, passthrough)[i::n]
    todo = [r for r in runs if not os.path.exists(os.path.join(r[0], "DONE"))]
    print(f"grid '{args.grid}', shard {args.shard}: {len(runs)} runs, {len(runs) - len(todo)} already done, "
          f"{len(todo)} to run with {args.workers} workers", flush=True)
    if args.dry_run:
        for _, cmd in todo:
            print("  python " + " ".join(cmd[1:]))
        return
    with ThreadPoolExecutor(args.workers) as pool:
        codes = list(pool.map(launch, todo))
    print(f"finished: {codes.count(0)} ok, {len(codes) - codes.count(0)} failed")


if __name__ == "__main__":
    main()
