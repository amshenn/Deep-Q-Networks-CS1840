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
