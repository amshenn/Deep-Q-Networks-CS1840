"""Plotting helpers for comparing the four DQN variants across seeds.

Adapted from the CS1840 imitation-learning pset's plot_losses (train.py), extended to plot the
mean over seeds with a 95% confidence band, one line per variant, and to draw several panels
(one per game) with a shared legend.
"""
import os

import matplotlib
matplotlib.use("Agg")  # save files without needing a display (e.g. on Open OnDemand)
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

VARIANT_ORDER = ["dqn", "double", "dueling", "double_dueling"]
LABELS = {"dqn": "DQN", "double": "Double", "dueling": "Dueling", "double_dueling": "Double+Dueling"}
# colorblind-checked palette; line styles give a second cue for print / grayscale
COLORS = {"dqn": "#257de0", "double": "#f47230", "dueling": "#00b894", "double_dueling": "#f2a600"}
STYLES = {"dqn": "-", "double": "--", "dueling": "-.", "double_dueling": ":"}
TEXT, GRID = "#333333", "#e6e6e6"


def mean_and_ci95(values):
    """values: array of shape (num_seeds, num_points). Returns the mean and the 95% CI half-width (t-distribution)."""
    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    mean = np.nanmean(values, axis=0)
    if n < 2:
        return mean, np.zeros_like(mean)
    half = stats.t.ppf(0.975, n - 1) * np.nanstd(values, axis=0, ddof=1) / np.sqrt(n)
    return mean, half


def _style(ax, title, ylabel, steps_axis=True):
    ax.set_title(title, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if steps_axis:
        ax.set_xlabel("environment steps", color=TEXT)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t / 1e6:g}M"))


def _save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {path}")


def draw_variants(ax, x, curves: dict, title: str, ylabel: str, zero_line: bool = False):
    """Draw one line per variant on `ax`: mean over seeds with a shaded 95% CI.

    x:      shared x values (e.g. environment steps), length num_points
    curves: {variant_name: array of shape (num_seeds, num_points)}
    """
    for variant in [v for v in VARIANT_ORDER if v in curves]:
        values = curves[variant]
        mean, half = mean_and_ci95(values)
        ax.plot(x, mean, color=COLORS[variant], ls=STYLES[variant], lw=2, label=LABELS[variant])
        ax.fill_between(x, mean - half, mean + half, color=COLORS[variant], alpha=0.15, lw=0)
    if zero_line:
        ax.axhline(0, color="#999999", lw=1)
    _style(ax, title, ylabel)


def plot_variants(x, curves: dict, title: str, ylabel: str, path: str, zero_line: bool = False):
    """Single-panel version of draw_variants, saved to `path`."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    draw_variants(ax, x, curves, title, ylabel, zero_line)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.08))
    _save(fig, path)


def plot_panels(panels: list, ylabel: str, path: str, zero_line: bool = False, suptitle: str = None):
    """Several draw_variants panels side by side with one shared legend.

    panels: list of (title, x, curves) tuples, one per panel
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.4), squeeze=False)
    for ax, (title, x, curves) in zip(axes[0], panels):
        draw_variants(ax, x, curves, title, ylabel, zero_line)
    found = {}  # legend entries from every panel, in variant order
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            found.setdefault(l, h)
    labels = [LABELS[v] for v in VARIANT_ORDER if LABELS[v] in found]
    handles = [found[l] for l in labels]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    if suptitle:
        fig.suptitle(suptitle, y=1.12, color=TEXT)
    fig.tight_layout()
    _save(fig, path)


def plot_bars(panels: list, ylabel: str, path: str):
    """Bar per variant (mean ± 95% CI) with one dot per seed, one panel per setting.

    panels: list of (title, {variant: list of per-seed values}) tuples
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.4), squeeze=False)
    for ax, (title, per_variant) in zip(axes[0], panels):
        variants = [v for v in VARIANT_ORDER if v in per_variant]
        for k, v in enumerate(variants):
            vals = np.asarray(per_variant[v], dtype=float)
            mean, half = mean_and_ci95(vals[:, None])
            ax.bar(k, mean[0], width=0.6, color=COLORS[v], edgecolor="white", linewidth=2)
            if len(vals) > 1:
                ax.errorbar(k, mean[0], yerr=half[0], color=TEXT, capsize=3, lw=1)
            ax.scatter(k + np.linspace(-0.12, 0.12, len(vals)), vals, s=12, color=TEXT, zorder=3)
        ax.set_xticks(range(len(variants)), [LABELS[v] for v in variants], rotation=15)
        ax.set_xlim(-0.6, max(len(variants), 4) - 0.4)  # constant bar width even with fewer variants
        _style(ax, title, ylabel, steps_axis=False)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, path)


def plot_grouped_bars(groups: list, per_group: dict, ylabel: str, title: str, path: str, group_label: str = ""):
    """Grouped bars: for each variant, one bar per group (e.g. full vs minimal action set), with seed dots.

    groups:    group names in order, e.g. ["full (6 actions)", "minimal (3 actions)"]
    per_group: {group: {variant: list of per-seed values}}
    """
    variants = [v for v in VARIANT_ORDER if all(v in per_group[g] for g in groups)]
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    shades = [1.0, 0.45, 0.25]  # first group solid, later groups lighter versions of the variant color
    for gi, g in enumerate(groups):
        for k, v in enumerate(variants):
            vals = np.asarray(per_group[g][v], dtype=float)
            mean, half = mean_and_ci95(vals[:, None])
            xpos = k + (gi - (len(groups) - 1) / 2) * width
            ax.bar(xpos, mean[0], width=width * 0.9, color=COLORS[v], alpha=shades[gi], edgecolor="white", linewidth=2,
                   hatch=None if gi == 0 else "//", label=g if k == 0 else None)
            if len(vals) > 1:
                ax.errorbar(xpos, mean[0], yerr=half[0], color=TEXT, capsize=3, lw=1)
            ax.scatter(xpos + np.linspace(-width / 5, width / 5, len(vals)), vals, s=10, color=TEXT, zorder=3)
    ax.set_xticks(range(len(variants)), [LABELS[v] for v in variants])
    _style(ax, title, ylabel, steps_axis=False)
    ax.grid(axis="x", visible=False)
    legend = ax.legend(frameon=False, title=group_label, fontsize=8)
    for patch in legend.get_patches():
        patch.set_facecolor("#888888")
    _save(fig, path)


def plot_paired_effects(panels: list, ylabel: str, path: str):
    """Plot paired per-seed differences, their means, and paired 95% confidence intervals.

    ``panels`` is a list of ``(title, {comparison_label: differences})`` tuples. A positive
    difference means the first variant named in the comparison did better (or had more bias).
    Pairing matching seeds removes much of the between-seed variation hidden by separate bars.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.7), squeeze=False, sharey=True)
    comparison_colors = ["#6c5ce7", "#00a8a8", "#e17055", "#d49b00"]
    for ax, (title, per_comparison) in zip(axes[0], panels):
        labels = list(per_comparison)
        for k, (label, raw_values) in enumerate(per_comparison.items()):
            values = np.asarray(raw_values, dtype=float)
            finite = values[np.isfinite(values)]
            if not len(finite):
                continue
            color = comparison_colors[k % len(comparison_colors)]
            jitter = np.linspace(-0.12, 0.12, len(finite))
            ax.scatter(k + jitter, finite, s=22, color=color, alpha=0.75, zorder=3)
            mean, half = mean_and_ci95(finite[:, None])
            ax.errorbar(k, mean[0], yerr=half[0], fmt="o", ms=6, color=TEXT,
                        mfc="white", mew=1.5, capsize=4, lw=1.5, zorder=4)
        ax.axhline(0, color="#888888", lw=1)
        ax.set_xticks(range(len(labels)), labels, rotation=22, ha="right")
        ax.set_xlim(-0.5, len(labels) - 0.5)
        _style(ax, title, ylabel, steps_axis=False)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, path)


def plot_factorial_interaction(settings: list, per_setting: dict, path: str):
    """Plot the paired Double x Dueling interaction for each setting.

    Interaction = Double+Dueling - Double - Dueling + DQN. Positive values mean synergy beyond
    the sum of the two individual AUC effects; zero means their effects are additive.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for k, setting in enumerate(settings):
        values = np.asarray(per_setting[setting], dtype=float)
        finite = values[np.isfinite(values)]
        jitter = np.linspace(-0.12, 0.12, len(finite))
        ax.scatter(k + jitter, finite, s=25, color="#6c5ce7", alpha=0.75, zorder=3)
        mean, half = mean_and_ci95(finite[:, None])
        ax.errorbar(k, mean[0], yerr=half[0], fmt="o", ms=7, color=TEXT,
                    mfc="white", mew=1.5, capsize=4, lw=1.5, zorder=4)
    ax.axhline(0, color="#888888", lw=1)
    ax.set_xticks(range(len(settings)), settings, rotation=15, ha="right")
    _style(ax, "Are Double and Dueling synergistic?", "AUC interaction", steps_axis=False)
    ax.grid(axis="x", visible=False)
    ax.text(0.01, 0.98, "positive = synergy beyond additive effects", transform=ax.transAxes,
            ha="left", va="top", fontsize=8, color="#666666")
    fig.tight_layout()
    _save(fig, path)


def plot_bias_performance(rows, path: str):
    """Relate paired bias reduction to paired AUC improvement when Double is enabled."""
    comparisons = list(dict.fromkeys(rows["comparison"]))
    settings = list(dict.fromkeys(rows["setting"]))
    setting_colors = dict(zip(settings, ["#257de0", "#f47230", "#00a878", "#9b59b6"]))
    fig, axes = plt.subplots(1, len(comparisons), figsize=(6 * len(comparisons), 4.2), squeeze=False,
                             sharex=True, sharey=True)
    for ax, comparison in zip(axes[0], comparisons):
        subset = rows[rows["comparison"] == comparison]
        for setting in settings:
            group = subset[subset["setting"] == setting]
            ax.scatter(group["bias_reduction"], group["auc_change"], s=36, alpha=0.8,
                       color=setting_colors[setting], label=title_of_setting(setting))
        finite = subset[["bias_reduction", "auc_change"]].dropna()
        if len(finite) >= 2 and finite.nunique().min() > 1:
            correlation = finite.corr().iloc[0, 1]
            ax.text(0.98, 0.04, f"pooled Pearson r = {correlation:+.2f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8, color="#666666")
        ax.axhline(0, color="#999999", lw=1)
        ax.axvline(0, color="#999999", lw=1)
        title = {"Double - DQN": "Add Double to DQN",
                 "Double+Dueling - Dueling": "Add Double to Dueling"}.get(comparison, comparison)
        ax.set_title(title, color=TEXT)
        ax.set_xlabel("Q-bias reduction (positive = less bias)", color=TEXT)
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("paired AUC change (positive = better)", color=TEXT)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(settings), frameon=False)
    fig.tight_layout()
    _save(fig, path)


def plot_seed_learning_curves(curves: dict, settings: list, path: str):
    """Plot every seed separately in a settings x variants diagnostic grid."""
    fig, axes = plt.subplots(len(settings), len(VARIANT_ORDER),
                             figsize=(4.0 * len(VARIANT_ORDER), 2.9 * len(settings)),
                             squeeze=False, sharex=True)
    seed_colors = plt.get_cmap("tab10")
    for row, setting in enumerate(settings):
        row_values = []
        for col, variant in enumerate(VARIANT_ORDER):
            ax = axes[row, col]
            if (setting, variant) not in curves:
                ax.set_visible(False)
                continue
            data = curves[(setting, variant)]
            for i, (seed, values) in enumerate(zip(data["seeds"], data["train"])):
                ax.plot(data["x"], values, color=seed_colors(int(seed) % 10), lw=1.2,
                        alpha=0.85, label=f"seed {seed}")
            row_values.append(data["train"])
            if row == 0:
                ax.set_title(LABELS[variant], color=TEXT)
            if col == 0:
                ax.set_ylabel(title_of_setting(setting) + "\nepisode return", color=TEXT)
            if row == len(settings) - 1:
                ax.set_xlabel("environment steps", color=TEXT)
            ax.grid(color=GRID)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t / 1e6:g}M"))
        if row_values:
            combined = np.concatenate([v.ravel() for v in row_values])
            finite = combined[np.isfinite(combined)]
            low, high = min(0.0, finite.min()), finite.max()
            margin = max((high - low) * 0.06, 0.2)
            for ax in axes[row]:
                if ax.get_visible():
                    ax.set_ylim(low - margin, high + margin)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.995),
               ncol=max(1, len(labels)), frameon=False)
    fig.tight_layout()
    _save(fig, path)


def title_of_setting(setting: str) -> str:
    """Compact setting title used where importing make_figures would create a cycle."""
    game, actions = setting.split("_")
    return f"{game.capitalize()} ({actions})"


def plot_training_phases(panels: list, path: str):
    """Plot mean return and 95% CI across seeds during early, middle and late training."""
    phases = ["Early", "Middle", "Late"]
    x = np.arange(len(phases))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.8), squeeze=False, sharey=False)
    for ax, (title, per_variant) in zip(axes[0], panels):
        for variant in [v for v in VARIANT_ORDER if v in per_variant]:
            values = np.asarray(per_variant[variant], dtype=float)
            mean, half = mean_and_ci95(values)
            ax.plot(x, mean, marker="o", color=COLORS[variant], ls=STYLES[variant], lw=2,
                    label=LABELS[variant])
            ax.fill_between(x, mean - half, mean + half, color=COLORS[variant], alpha=0.12, lw=0)
        ax.set_xticks(x, phases)
        _style(ax, title, "mean training return", steps_axis=False)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    fig.tight_layout()
    _save(fig, path)


def plot_win_rates(table, path: str):
    """Heatmaps of paired treatment win rates; for Q-bias, lower counts as better."""
    metrics = list(dict.fromkeys(table["metric"]))
    settings = list(dict.fromkeys(table["setting"]))
    comparisons = list(dict.fromkeys(table["comparison"]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.2), squeeze=False)
    titles = {"auc": "AUC (higher is better)", "final_return": "Final return (higher is better)",
              "q_bias_mean": "Mean Q-bias (lower is better)"}
    for ax, metric in zip(axes[0], metrics):
        subset = table[table["metric"] == metric]
        matrix = np.full((len(settings), len(comparisons)), np.nan)
        for i, setting in enumerate(settings):
            for j, comparison in enumerate(comparisons):
                row = subset[(subset["setting"] == setting) & (subset["comparison"] == comparison)]
                if len(row):
                    matrix[i, j] = row.iloc[0]["treatment_win_rate"]
        ax.imshow(matrix, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        for i in range(len(settings)):
            for j in range(len(comparisons)):
                if np.isfinite(matrix[i, j]):
                    color = "white" if matrix[i, j] < 0.2 or matrix[i, j] > 0.8 else TEXT
                    ax.text(j, i, f"{matrix[i, j]:.0%}", ha="center", va="center", color=color, fontsize=9)
        short_comparisons = [label.replace("Double+Dueling", "Double+Duel") for label in comparisons]
        ax.set_xticks(range(len(comparisons)), short_comparisons, rotation=25, ha="right")
        ax.set_yticks(range(len(settings)), [title_of_setting(s) for s in settings])
        ax.set_title(titles.get(metric, metric), color=TEXT)
        ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.27, top=0.88, wspace=0.32)
    _save(fig, path)


def plot_correlation_heatmaps(per_seed, settings: list, path: str):
    """Pearson correlation matrices across the 20 variant x seed runs in each setting."""
    metrics = ["q_bias_mean", "auc", "final_return"]
    labels = ["Mean Q-bias", "AUC", "Final return"]
    fig, axes = plt.subplots(1, len(settings), figsize=(4.2 * len(settings), 3.8), squeeze=False)
    for ax, setting in zip(axes[0], settings):
        subset = per_seed[per_seed["setting"] == setting]
        matrix = subset[metrics].corr(method="pearson").to_numpy()
        ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm", aspect="equal")
        for i in range(len(metrics)):
            for j in range(len(metrics)):
                color = "white" if abs(matrix[i, j]) > 0.55 else TEXT
                ax.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", color=color, fontsize=9)
        ax.set_xticks(range(len(metrics)), labels, rotation=25, ha="right")
        ax.set_yticks(range(len(metrics)), labels)
        ax.set_title(title_of_setting(setting), color=TEXT)
        ax.spines[:].set_visible(False)
    fig.suptitle("Run-level associations (descriptive, not causal)", y=1.02, color=TEXT)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.22, top=0.88, wspace=0.35)
    _save(fig, path)
