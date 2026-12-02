"""Turn finished runs into every figure and the summary table.

  python make_figures.py                                   # reads ./results, writes ./figures
  python make_figures.py --results_dir results --out figures

Like the triad pset's experiments.py, this one command reproduces every figure. Only runs with
a DONE file are used, so it can be re-run while experiments are still going.

Outputs:
  learning_curves.png   training episode return over training (mean ± 95% CI over seeds), one panel per setting
  eval_return.png       evaluation return over training (ε = 0.01)
  q_bias.png            overestimation bias: predicted Q minus actual discounted return, over training
  final_return.png      final performance per variant, one dot per seed
  auc.png               area under the learning curve (sample efficiency), one dot per seed
  action_ablation.png   Breakout, full vs minimal action set (only if both have finished runs)
  summary.csv           one row per setting x variant with every number above
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from plotting import VARIANT_ORDER, mean_and_ci95, plot_bars, plot_grouped_bars, plot_panels


def load_runs(results_dir):
    """One dict per finished run: setting (e.g. breakout_full), variant, seed, config and the three CSV logs."""
    runs = []
    for done in sorted(glob.glob(os.path.join(results_dir, "*", "*", "seed*", "DONE"))):
        run_dir = os.path.dirname(done)
        config = json.load(open(os.path.join(run_dir, "config.json")))
        runs.append(dict(
            setting=os.path.basename(os.path.dirname(os.path.dirname(run_dir))),
            variant=config["variant"], seed=config["seed"], steps=config["total_timesteps"],
            episodes=pd.read_csv(os.path.join(run_dir, "episodes.csv")),
            eval=pd.read_csv(os.path.join(run_dir, "eval.csv")),
        ))
    return runs


def binned_returns(episodes, total_steps, n_bins):
    """Average training-episode return in each of n_bins equal windows of environment steps.
    A window in which no episode finished repeats the previous window's value."""
    edges = np.linspace(0, total_steps, n_bins + 1)
    which = np.clip(np.digitize(episodes["step"], edges[1:-1]), 0, n_bins - 1)
    means = pd.Series(episodes["return"].values).groupby(which).mean().reindex(range(n_bins))
    return edges[1:], means.ffill().fillna(0.0).values


def title_of(setting):
    game, actions = setting.split("_")
    return f"{game.capitalize()} ({actions} actions)"


def summarize(runs, n_bins, final_frac):
    """Per setting x variant: curves for plotting and a row of summary numbers."""
    curves, rows = {}, []
    for setting in sorted({r["setting"] for r in runs}):
        for variant in VARIANT_ORDER:
            rs = [r for r in runs if r["setting"] == setting and r["variant"] == variant]
            if not rs:
                continue
            steps = min(r["steps"] for r in rs)
            train = np.array([binned_returns(r["episodes"], steps, n_bins)[1] for r in rs])
            x = binned_returns(rs[0]["episodes"], steps, n_bins)[0]
            eval_steps = sorted(set.intersection(*[set(r["eval"]["step"]) for r in rs]))
            eval_ret = np.array([r["eval"].set_index("step").loc[eval_steps, "return_mean"].values for r in rs])
            q_bias = np.array([r["eval"].set_index("step").loc[eval_steps, "q_bias"].values for r in rs])
            curves[(setting, variant)] = dict(x=x, train=train, eval_x=np.array(eval_steps), eval=eval_ret, q_bias=q_bias)

            auc = train.mean(axis=1)  # mean training return over the whole run = normalized area under the curve
            cutoff = steps * (1 - final_frac)  # final return: episodes finishing in the last final_frac of training
            final = np.array([r["episodes"].loc[r["episodes"]["step"] >= cutoff, "return"].mean() for r in rs])
            last_eval = eval_ret[:, -1]
            last_bias = q_bias[:, -1]
            mean_bias = np.nanmean(q_bias, axis=1)
            row = dict(setting=setting, variant=variant, n_seeds=len(rs), steps=steps)
            for name, vals in (("auc", auc), ("final_return", final), ("final_eval_return", last_eval),
                               ("q_bias_final", last_bias), ("q_bias_mean", mean_bias)):
                m, h = mean_and_ci95(vals[:, None])
                row[f"{name}_mean"], row[f"{name}_ci95"] = m[0], (h[0] if len(rs) > 1 else np.nan)
            row["final_return_std"] = final.std(ddof=1) if len(rs) > 1 else np.nan  # stability across seeds
            row["_auc"], row["_final"] = auc, final
            rows.append(row)
    return curves, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Make every figure and the summary table from finished runs")
    parser.add_argument("--results_dir", default="./results")
    parser.add_argument("--out", default="./figures")
    parser.add_argument("--bins", type=int, default=40, help="points per learning curve")
    parser.add_argument("--final_frac", type=float, default=0.1, help="final return = mean over the last fraction of training")
    args = parser.parse_args()

    runs = load_runs(args.results_dir)
    if not runs:
        raise SystemExit(f"No finished runs found under {args.results_dir}")
    print(f"{len(runs)} finished runs")
    curves, summary = summarize(runs, args.bins, args.final_frac)
    settings = list(dict.fromkeys(summary["setting"]))
    os.makedirs(args.out, exist_ok=True)

    def panels(key, xkey):
        out = []
        for s in settings:
            available = [v for v in VARIANT_ORDER if (s, v) in curves]
            out.append((title_of(s), curves[(s, available[0])][xkey], {v: curves[(s, v)][key] for v in available}))
        return out

    plot_panels(panels("train", "x"), "episode return (training)", os.path.join(args.out, "learning_curves.png"))
    plot_panels(panels("eval", "eval_x"), "evaluation return", os.path.join(args.out, "eval_return.png"))
    plot_panels(panels("q_bias", "eval_x"), "Q − actual return", os.path.join(args.out, "q_bias.png"), zero_line=True)

    by = lambda col: [(title_of(s), {r.variant: r[col] for _, r in summary[summary.setting == s].iterrows()}) for s in settings]
    plot_bars(by("_final"), f"final return (last {args.final_frac:.0%})", os.path.join(args.out, "final_return.png"))
    plot_bars(by("_auc"), "area under curve (mean return)", os.path.join(args.out, "auc.png"))

    if {"breakout_full", "breakout_minimal"} <= set(settings):
        per_group = {label: {r.variant: r["_auc"] for _, r in summary[summary.setting == s].iterrows()}
                     for label, s in (("all 6 actions", "breakout_full"), ("minimal 3 actions", "breakout_minimal"))}
        plot_grouped_bars(list(per_group), per_group, "area under curve (mean return)",
                          "Breakout: does Dueling help more with redundant actions?",
                          os.path.join(args.out, "action_ablation.png"), group_label="action set")

    table = summary.drop(columns=["_auc", "_final"])
    table.to_csv(os.path.join(args.out, "summary.csv"), index=False, float_format="%.4f")
    print(f"Saved table to {os.path.join(args.out, 'summary.csv')}\n")
    cols = ["setting", "variant", "n_seeds", "auc_mean", "final_return_mean", "final_return_std", "q_bias_mean_mean"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
