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
  paired_auc.png        per-seed AUC differences for each algorithm toggle
  paired_q_bias.png     per-seed mean-bias differences for each algorithm toggle
  factorial_interaction.png  Double x Dueling AUC interaction, one dot per paired seed
  bias_performance.png   paired Q-bias reduction versus AUC improvement when Double is enabled
  per_seed_learning_curves.png  every seed separately, to expose divergent or failed runs
  training_phases.png    algorithm performance during the early, middle and late thirds
  win_rates.png          paired treatment win rates for AUC, final return and Q-bias
  correlation_heatmaps.png  run-level metric correlations within each setting
  summary.csv           one row per setting x variant with every number above
  paired_effects.csv    underlying per-seed differences used in the paired plots
  hypothesis_results.csv  effect sizes, paired 95% CIs and hypothesis verdicts
  bias_performance.csv  underlying paired seed values for the bias/performance plot
  training_phases.csv   per-seed early, middle and late returns
  win_rates.csv         direction-aware paired wins, ties and losses
  statistical_tests.csv bootstrap CIs and exact paired sign-flip tests for the hypotheses
  correlations.csv      run-level and paired-effect Pearson/Spearman correlations
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

from plotting import (VARIANT_ORDER, mean_and_ci95, plot_bars, plot_factorial_interaction,
                      plot_bias_performance, plot_grouped_bars, plot_paired_effects, plot_panels,
                      plot_correlation_heatmaps, plot_seed_learning_curves, plot_training_phases,
                      plot_win_rates)


PAIRED_COMPARISONS = {
    "Double - DQN": ("double", "dqn"),
    "Double+Dueling - Dueling": ("double_dueling", "dueling"),
    "Dueling - DQN": ("dueling", "dqn"),
    "Double+Dueling - Double": ("double_dueling", "double"),
}
PAIRED_PLOT_LABELS = {
    "Double - DQN": "Double effect\n(no Dueling)",
    "Double+Dueling - Dueling": "Double effect\n(with Dueling)",
    "Dueling - DQN": "Dueling effect\n(no Double)",
    "Double+Dueling - Double": "Dueling effect\n(with Double)",
}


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


def phase_returns(train_curve):
    """Mean return during equal early, middle and late portions of a binned learning curve."""
    return np.array([np.nanmean(part) for part in np.array_split(np.asarray(train_curve, dtype=float), 3)])


def summarize(runs, n_bins, final_frac):
    """Per setting x variant: curves for plotting and a row of summary numbers."""
    curves, rows, seed_rows = {}, [], []
    for setting in sorted({r["setting"] for r in runs}):
        for variant in VARIANT_ORDER:
            rs = sorted((r for r in runs if r["setting"] == setting and r["variant"] == variant),
                        key=lambda r: r["seed"])
            if not rs:
                continue
            steps = min(r["steps"] for r in rs)
            train = np.array([binned_returns(r["episodes"], steps, n_bins)[1] for r in rs])
            x = binned_returns(rs[0]["episodes"], steps, n_bins)[0]
            eval_steps = sorted(set.intersection(*[set(r["eval"]["step"]) for r in rs]))
            eval_ret = np.array([r["eval"].set_index("step").loc[eval_steps, "return_mean"].values for r in rs])
            q_bias = np.array([r["eval"].set_index("step").loc[eval_steps, "q_bias"].values for r in rs])
            curves[(setting, variant)] = dict(x=x, train=train, seeds=np.array([r["seed"] for r in rs]),
                                              eval_x=np.array(eval_steps), eval=eval_ret, q_bias=q_bias)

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
            for run, train_i, auc_i, final_i, eval_i, last_bias_i, mean_bias_i in zip(
                    rs, train, auc, final, last_eval, last_bias, mean_bias):
                early, middle, late = phase_returns(train_i)
                seed_rows.append(dict(
                    setting=setting, variant=variant, seed=run["seed"], auc=auc_i,
                    final_return=final_i, final_eval_return=eval_i,
                    q_bias_final=last_bias_i, q_bias_mean=mean_bias_i,
                    early_return=early, middle_return=middle, late_return=late,
                ))
    return curves, pd.DataFrame(rows), pd.DataFrame(seed_rows)


def paired_values(per_seed, setting, treatment, control, metric):
    """Return matching seed IDs and treatment-control differences for one setting and metric."""
    subset = per_seed[per_seed["setting"] == setting]
    wide = subset.pivot(index="seed", columns="variant", values=metric)
    if treatment not in wide or control not in wide:
        return np.array([], dtype=int), np.array([], dtype=float)
    paired = wide[[treatment, control]].dropna().sort_index()
    return paired.index.to_numpy(), (paired[treatment] - paired[control]).to_numpy(dtype=float)


def paired_effect_rows(per_seed, metrics=("auc", "final_return", "q_bias_mean")):
    """One row per paired seed difference for every standard algorithm comparison."""
    rows = []
    for setting in sorted(per_seed["setting"].unique()):
        for comparison, (treatment, control) in PAIRED_COMPARISONS.items():
            for metric in metrics:
                seeds, values = paired_values(per_seed, setting, treatment, control, metric)
                rows.extend(dict(setting=setting, comparison=comparison, treatment=treatment,
                                 control=control, metric=metric, seed=seed, difference=value)
                            for seed, value in zip(seeds, values))
    return pd.DataFrame(rows)


def factorial_values(per_seed, setting, metric="auc"):
    """Double x Dueling interaction per seed: DD - Double - Dueling + DQN."""
    subset = per_seed[per_seed["setting"] == setting]
    wide = subset.pivot(index="seed", columns="variant", values=metric)
    needed = ["dqn", "double", "dueling", "double_dueling"]
    if not set(needed) <= set(wide.columns):
        return np.array([], dtype=int), np.array([], dtype=float)
    wide = wide[needed].dropna().sort_index()
    values = wide["double_dueling"] - wide["double"] - wide["dueling"] + wide["dqn"]
    return wide.index.to_numpy(), values.to_numpy(dtype=float)


def bias_performance_rows(per_seed):
    """Paired Double effects on mean Q-bias, AUC and final return for every matching seed."""
    rows = []
    for setting in sorted(per_seed["setting"].unique()):
        for comparison, treatment, control in (
                ("Double - DQN", "double", "dqn"),
                ("Double+Dueling - Dueling", "double_dueling", "dueling")):
            subset = per_seed[per_seed["setting"] == setting]
            wide = subset.pivot(index="seed", columns="variant",
                                values=["q_bias_mean", "auc", "final_return"])
            required = [(metric, variant) for metric in ("q_bias_mean", "auc", "final_return")
                        for variant in (treatment, control)]
            if not set(required) <= set(wide.columns):
                continue
            paired = wide[required].dropna().sort_index()
            for seed, row in paired.iterrows():
                rows.append(dict(
                    setting=setting, comparison=comparison, seed=seed,
                    bias_reduction=row[("q_bias_mean", control)] - row[("q_bias_mean", treatment)],
                    auc_change=row[("auc", treatment)] - row[("auc", control)],
                    final_return_change=(row[("final_return", treatment)] -
                                         row[("final_return", control)]),
                ))
    return pd.DataFrame(rows)


def win_rate_rows(per_seed):
    """Direction-aware wins for every paired comparison; lower Q-bias counts as better."""
    rows = []
    for setting in sorted(per_seed["setting"].unique()):
        for comparison, (treatment, control) in PAIRED_COMPARISONS.items():
            for metric in ("auc", "final_return", "q_bias_mean"):
                _, differences = paired_values(per_seed, setting, treatment, control, metric)
                finite = differences[np.isfinite(differences)]
                ties = np.isclose(finite, 0.0, atol=1e-12)
                better = finite < 0 if metric == "q_bias_mean" else finite > 0
                wins, n_ties = int(np.sum(better & ~ties)), int(np.sum(ties))
                n = len(finite)
                rows.append(dict(
                    setting=setting, comparison=comparison, treatment=treatment, control=control,
                    metric=metric, better_direction="lower" if metric == "q_bias_mean" else "higher",
                    n_pairs=n, treatment_wins=wins, ties=n_ties,
                    treatment_losses=n - wins - n_ties,
                    treatment_win_rate=wins / n if n else np.nan,
                ))
    return pd.DataFrame(rows)


def hypothesis_effect_samples(per_seed):
    """One row per seed-level effect used to evaluate each pre-specified hypothesis."""
    rows = []
    settings = sorted(per_seed["setting"].unique())

    def add(hypothesis, setting, metric, comparison, seeds, values, direction):
        rows.extend(dict(hypothesis=hypothesis, setting=setting, metric=metric, comparison=comparison,
                         expected_direction=direction, seed=seed, effect=value)
                    for seed, value in zip(seeds, values))

    for setting in settings:
        for label, treatment, control in (
                ("Double - DQN", "double", "dqn"),
                ("Double+Dueling - Dueling", "double_dueling", "dueling")):
            seeds, values = paired_values(per_seed, setting, treatment, control, "q_bias_mean")
            add("H1_double_reduces_bias", setting, "q_bias_mean", label, seeds, values, "negative")

        for label, treatment, control in (
                ("Dueling - DQN", "dueling", "dqn"),
                ("Double+Dueling - Double", "double_dueling", "double")):
            seeds, values = paired_values(per_seed, setting, treatment, control, "auc")
            add("H2_dueling_improves_auc", setting, "auc", label, seeds, values, "positive")

    if {"breakout_full", "breakout_minimal"} <= set(settings):
        for label, treatment, control in (
                ("Dueling - DQN", "dueling", "dqn"),
                ("Double+Dueling - Double", "double_dueling", "double")):
            full_seeds, full = paired_values(per_seed, "breakout_full", treatment, control, "auc")
            min_seeds, minimal = paired_values(per_seed, "breakout_minimal", treatment, control, "auc")
            full_by_seed, min_by_seed = dict(zip(full_seeds, full)), dict(zip(min_seeds, minimal))
            common = sorted(set(full_by_seed) & set(min_by_seed))
            values = np.array([full_by_seed[s] - min_by_seed[s] for s in common])
            add("H3_dueling_benefits_from_redundancy", "breakout_full-minus-minimal", "auc_interaction",
                label, common, values, "positive")

    for setting in settings:
        seeds, values = factorial_values(per_seed, setting, "auc")
        add("H4_double_dueling_synergy", setting, "auc_interaction",
            "DD - Double - Dueling + DQN", seeds, values, "positive")
    return pd.DataFrame(rows)


def bootstrap_mean_ci(values, rng, n_boot=10_000, confidence=0.95):
    """Percentile paired-bootstrap CI for a mean effect (resampling paired differences)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    alpha = (1 - confidence) / 2
    return tuple(np.quantile(samples, [alpha, 1 - alpha]))


def exact_sign_flip_pvalues(values, expected_direction):
    """Exact paired randomization p-values under a symmetric zero-effect null."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    observed = values.mean()
    null = np.array([(values * signs).mean()
                     for signs in itertools.product((-1.0, 1.0), repeat=len(values))])
    tolerance = 1e-12
    two_sided = np.mean(np.abs(null) >= abs(observed) - tolerance)
    if expected_direction == "negative":
        directional = np.mean(null <= observed + tolerance)
    else:
        directional = np.mean(null >= observed - tolerance)
    return float(two_sided), float(directional)


def holm_adjust(pvalues):
    """Holm family-wise-error adjustment, preserving the original order."""
    pvalues = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(pvalues), np.nan)
    finite_indices = np.flatnonzero(np.isfinite(pvalues))
    order = finite_indices[np.argsort(pvalues[finite_indices])]
    running = 0.0
    m = len(order)
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def statistical_test_results(per_seed, n_boot=10_000, random_seed=1840):
    """Bootstrap CIs and exact paired tests; Holm correction is applied within each hypothesis."""
    samples = hypothesis_effect_samples(per_seed)
    rng = np.random.default_rng(random_seed)
    rows = []
    keys = ["hypothesis", "setting", "metric", "comparison", "expected_direction"]
    for key, group in samples.groupby(keys, sort=False):
        values = group["effect"].to_numpy(dtype=float)
        low, high = bootstrap_mean_ci(values, rng, n_boot=n_boot)
        p_two, p_directional = exact_sign_flip_pvalues(values, key[-1])
        rows.append(dict(zip(keys, key), n_pairs=len(values), estimate=float(np.mean(values)),
                         bootstrap_ci95_low=low, bootstrap_ci95_high=high,
                         exact_p_two_sided=p_two, exact_p_directional=p_directional))
    table = pd.DataFrame(rows)
    table["holm_p_directional"] = np.nan
    for hypothesis in table["hypothesis"].unique():
        mask = table["hypothesis"] == hypothesis
        table.loc[mask, "holm_p_directional"] = holm_adjust(table.loc[mask, "exact_p_directional"])
    direction_matches = ((table.expected_direction == "positive") & (table.estimate > 0)) | \
                        ((table.expected_direction == "negative") & (table.estimate < 0))
    table["significant_directional_0.05"] = direction_matches & (table.exact_p_directional < 0.05)
    table["significant_after_holm_0.05"] = direction_matches & (table.holm_p_directional < 0.05)
    return table


def _correlation_row(analysis, scope, comparison, x_metric, y_metric, x, y):
    """Pearson and rank-based Spearman correlations after dropping non-finite pairs."""
    frame = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 2 or frame.nunique().min() < 2:
        pearson = spearman = np.nan
    else:
        pearson = frame["x"].corr(frame["y"], method="pearson")
        spearman = frame["x"].rank().corr(frame["y"].rank(), method="pearson")
    return dict(analysis=analysis, scope=scope, comparison=comparison, x_metric=x_metric,
                y_metric=y_metric, n=len(frame), pearson_r=pearson, spearman_r=spearman)


def correlation_rows(per_seed, bias_performance):
    """Separate descriptive run-level associations from correlations of paired Double effects."""
    rows = []
    settings = sorted(per_seed["setting"].unique())
    metric_pairs = [("q_bias_mean", "auc"), ("q_bias_mean", "final_return"), ("auc", "final_return")]
    for setting in settings:
        subset = per_seed[per_seed.setting == setting]
        for x_metric, y_metric in metric_pairs:
            rows.append(_correlation_row("run_level", setting, "all variants",
                                         x_metric, y_metric, subset[x_metric], subset[y_metric]))

    standardized = per_seed.copy()
    for metric in ("q_bias_mean", "auc", "final_return"):
        standardized[metric] = standardized.groupby("setting")[metric].transform(
            lambda values: (values - values.mean()) / values.std(ddof=0))
    for x_metric, y_metric in metric_pairs:
        rows.append(_correlation_row("run_level", "pooled_within_setting_z", "all variants",
                                     x_metric, y_metric, standardized[x_metric], standardized[y_metric]))

    for comparison in bias_performance["comparison"].unique():
        comparison_rows = bias_performance[bias_performance.comparison == comparison].copy()
        for setting in settings:
            subset = comparison_rows[comparison_rows.setting == setting]
            for y_metric in ("auc_change", "final_return_change"):
                rows.append(_correlation_row("paired_double_effect", setting, comparison,
                                             "bias_reduction", y_metric,
                                             subset["bias_reduction"], subset[y_metric]))
        for metric in ("bias_reduction", "auc_change", "final_return_change"):
            comparison_rows[metric] = comparison_rows.groupby("setting")[metric].transform(
                lambda values: (values - values.mean()) / values.std(ddof=0))
        for y_metric in ("auc_change", "final_return_change"):
            rows.append(_correlation_row("paired_double_effect", "pooled_within_setting_z", comparison,
                                         "bias_reduction", y_metric,
                                         comparison_rows["bias_reduction"], comparison_rows[y_metric]))
    return pd.DataFrame(rows)


def effect_result(hypothesis, setting, metric, comparison, values, expected_direction):
    """Summarize paired effects and classify only CIs wholly on one side of zero."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    mean, half = mean_and_ci95(values[:, None])
    estimate, ci95 = float(mean[0]), float(half[0]) if len(values) > 1 else np.nan
    lower, upper = estimate - ci95, estimate + ci95
    if expected_direction == "negative":
        verdict = "supported" if upper < 0 else ("contradicted" if lower > 0 else "inconclusive")
        n_expected = int(np.sum(values < 0))
    else:
        verdict = "supported" if lower > 0 else ("contradicted" if upper < 0 else "inconclusive")
        n_expected = int(np.sum(values > 0))
    return dict(hypothesis=hypothesis, setting=setting, metric=metric, comparison=comparison,
                estimate=estimate, ci95=ci95, ci95_low=lower, ci95_high=upper,
                expected_direction=expected_direction, n_pairs=len(values),
                n_expected_direction=n_expected, verdict=verdict)


def hypothesis_results(per_seed):
    """Build the compact, pre-specified evidence table for the four README hypotheses."""
    rows = []
    settings = sorted(per_seed["setting"].unique())

    # H1: toggling Double should reduce mean empirical Q-bias, with and without Dueling.
    for setting in settings:
        for label, treatment, control in (
                ("Double - DQN", "double", "dqn"),
                ("Double+Dueling - Dueling", "double_dueling", "dueling")):
            _, values = paired_values(per_seed, setting, treatment, control, "q_bias_mean")
            rows.append(effect_result("H1_double_reduces_bias", setting, "q_bias_mean",
                                      label, values, "negative"))

    # H2: toggling Dueling should improve sample efficiency, with and without Double.
    for setting in settings:
        for label, treatment, control in (
                ("Dueling - DQN", "dueling", "dqn"),
                ("Double+Dueling - Double", "double_dueling", "double")):
            _, values = paired_values(per_seed, setting, treatment, control, "auc")
            rows.append(effect_result("H2_dueling_improves_auc", setting, "auc",
                                      label, values, "positive"))

    # H3: the Dueling AUC advantage should be larger with all actions than with the minimal set.
    if {"breakout_full", "breakout_minimal"} <= set(settings):
        for label, treatment, control in (
                ("Dueling - DQN", "dueling", "dqn"),
                ("Double+Dueling - Double", "double_dueling", "double")):
            full_seeds, full = paired_values(per_seed, "breakout_full", treatment, control, "auc")
            min_seeds, minimal = paired_values(per_seed, "breakout_minimal", treatment, control, "auc")
            full_by_seed, min_by_seed = dict(zip(full_seeds, full)), dict(zip(min_seeds, minimal))
            common = sorted(set(full_by_seed) & set(min_by_seed))
            interaction = np.array([full_by_seed[s] - min_by_seed[s] for s in common])
            rows.append(effect_result("H3_dueling_benefits_from_redundancy", "breakout_full-minus-minimal",
                                      "auc_interaction", label, interaction, "positive"))

    # H4 is operationalized as synergy beyond additive AUC effects.
    for setting in settings:
        _, values = factorial_values(per_seed, setting, "auc")
        rows.append(effect_result("H4_double_dueling_synergy", setting, "auc_interaction",
                                  "DD - Double - Dueling + DQN", values, "positive"))
    return pd.DataFrame(rows)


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
    curves, summary, per_seed = summarize(runs, args.bins, args.final_frac)
    settings = list(dict.fromkeys(summary["setting"]))
    os.makedirs(args.out, exist_ok=True)

    def panels(key, xkey):
        out = []
        for s in settings:
            available = [v for v in VARIANT_ORDER if (s, v) in curves]
            out.append((title_of(s), curves[(s, available[0])][xkey], {v: curves[(s, v)][key] for v in available}))
        return out

    plot_panels(panels("train", "x"), "Training episode return", os.path.join(args.out, "learning_curves.png"))
    plot_panels(panels("eval", "eval_x"), "Evaluation episode return", os.path.join(args.out, "eval_return.png"))
    plot_panels(panels("q_bias", "eval_x"), "Predicted Q − realized return",
                os.path.join(args.out, "q_bias.png"), zero_line=True)

    by = lambda col: [(title_of(s), {r.variant: r[col] for _, r in summary[summary.setting == s].iterrows()}) for s in settings]
    plot_bars(by("_final"), f"Late-training return (last {args.final_frac:.0%})",
              os.path.join(args.out, "final_return.png"))
    plot_bars(by("_auc"), "Average return across training", os.path.join(args.out, "auc.png"))

    if {"breakout_full", "breakout_minimal"} <= set(settings):
        per_group = {label: {r.variant: r["_auc"] for _, r in summary[summary.setting == s].iterrows()}
                     for label, s in (("all 6 actions", "breakout_full"), ("minimal 3 actions", "breakout_minimal"))}
        plot_grouped_bars(list(per_group), per_group, "Average return across training",
                          "Breakout: full vs. minimal action set",
                          os.path.join(args.out, "action_ablation.png"), group_label="Actions")

    paired = paired_effect_rows(per_seed)
    paired.to_csv(os.path.join(args.out, "paired_effects.csv"), index=False, float_format="%.6f")
    paired_plot_comparisons = {
        "auc": ["Dueling - DQN", "Double+Dueling - Double"],
        "q_bias_mean": ["Double - DQN", "Double+Dueling - Dueling"],
    }
    for metric, filename, ylabel in (
            ("auc", "paired_auc.png", "Change in sample efficiency\n(positive = improvement)"),
            ("q_bias_mean", "paired_q_bias.png", "Change in mean Q-bias\n(negative = less overestimation)")):
        paired_panels = []
        for setting in settings:
            values = {}
            for comparison in paired_plot_comparisons[metric]:
                rows = paired[(paired.setting == setting) & (paired.metric == metric) &
                              (paired.comparison == comparison)]
                values[PAIRED_PLOT_LABELS[comparison]] = rows.sort_values("seed")["difference"].to_numpy()
            paired_panels.append((title_of(setting), values))
        plot_paired_effects(paired_panels, ylabel, os.path.join(args.out, filename))

    interactions = {}
    for setting in settings:
        _, interactions[setting] = factorial_values(per_seed, setting)
    plot_factorial_interaction([title_of(s) for s in settings],
                               {title_of(s): interactions[s] for s in settings},
                               os.path.join(args.out, "factorial_interaction.png"))

    hypotheses = hypothesis_results(per_seed)
    hypotheses.to_csv(os.path.join(args.out, "hypothesis_results.csv"), index=False, float_format="%.6f")

    bias_performance = bias_performance_rows(per_seed)
    bias_performance.to_csv(os.path.join(args.out, "bias_performance.csv"), index=False, float_format="%.6f")
    plot_bias_performance(bias_performance, os.path.join(args.out, "bias_performance.png"))

    plot_seed_learning_curves(curves, settings, os.path.join(args.out, "per_seed_learning_curves.png"))

    phase_columns = ["early_return", "middle_return", "late_return"]
    phases_long = per_seed.melt(id_vars=["setting", "variant", "seed"], value_vars=phase_columns,
                                var_name="phase", value_name="return")
    phases_long["phase"] = phases_long["phase"].str.replace("_return", "", regex=False)
    phases_long.to_csv(os.path.join(args.out, "training_phases.csv"), index=False, float_format="%.6f")
    phase_panels = []
    for setting in settings:
        per_variant = {}
        for variant in VARIANT_ORDER:
            rows = per_seed[(per_seed.setting == setting) & (per_seed.variant == variant)].sort_values("seed")
            if len(rows):
                per_variant[variant] = rows[phase_columns].to_numpy(dtype=float)
        phase_panels.append((title_of(setting), per_variant))
    plot_training_phases(phase_panels, os.path.join(args.out, "training_phases.png"))

    win_rates = win_rate_rows(per_seed)
    win_rates.to_csv(os.path.join(args.out, "win_rates.csv"), index=False, float_format="%.6f")
    plot_win_rates(win_rates, os.path.join(args.out, "win_rates.png"))

    statistical_tests = statistical_test_results(per_seed)
    statistical_tests.to_csv(os.path.join(args.out, "statistical_tests.csv"), index=False, float_format="%.6f")

    correlations = correlation_rows(per_seed, bias_performance)
    correlations.to_csv(os.path.join(args.out, "correlations.csv"), index=False, float_format="%.6f")
    plot_correlation_heatmaps(per_seed, settings, os.path.join(args.out, "correlation_heatmaps.png"))

    table = summary.drop(columns=["_auc", "_final"])
    table.to_csv(os.path.join(args.out, "summary.csv"), index=False, float_format="%.4f")
    print(f"Saved table to {os.path.join(args.out, 'summary.csv')}\n")
    print(f"Saved paired effects, hypothesis tests and correlation tables to {args.out}\n")
    cols = ["setting", "variant", "n_seeds", "auc_mean", "final_return_mean", "final_return_std", "q_bias_mean_mean"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
