"""Small plotting helpers for the EDA notebook. Each returns a matplotlib Figure.

Save figures with :func:`save_fig` so every PNG lands in ``eda.figures_dir`` with a
predictable name the dashboard can load.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SPLIT_COLORS = {"train": "tab:blue", "validation": "tab:orange", "test": "tab:green"}


def save_fig(fig: Figure, figures_dir: Path, name: str, dpi: int = 110) -> Path:
    """Save ``fig`` as ``<figures_dir>/<name>.png`` and return the path."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    logger.debug("Saved %s", path)
    return path


def time_series(s: pd.Series, title: str, ylabel: str, daily_mean: bool = True) -> Figure:
    """Full hourly series (thin) with its daily mean (thick) over local time."""
    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.plot(s.index, s.to_numpy(), lw=0.3, alpha=0.5, color="tab:blue", label="hourly")
    if daily_mean:
        d = s.resample("D").mean()
        ax.plot(d.index, d.to_numpy(), lw=1.2, color="tab:red", label="daily mean")
    ax.set(title=title, ylabel=ylabel, xlabel="local time")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    return fig


def zooms(windows: dict[str, pd.Series], title: str, ylabel: str) -> Figure:
    """One panel per labelled window (e.g. a summer and a winter fortnight)."""
    fig, axes = plt.subplots(1, len(windows), figsize=(14, 3.2), sharey=True, squeeze=False)
    for ax, (label, s) in zip(axes[0], windows.items()):
        ax.plot(s.index, s.to_numpy(), lw=1.0, marker=".", ms=2)
        ax.set(title=f"{title} — {label}", xlabel="local time")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(ylabel)
    fig.tight_layout()
    return fig


def histograms(data: dict[str, pd.Series], bins: int = 50, ncols: int = 4) -> Figure:
    """Grid of histograms, one per series."""
    nrows = int(np.ceil(len(data) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for ax, (label, s) in zip(axes.flat, data.items()):
        ax.hist(s.dropna(), bins=bins, color="tab:blue", alpha=0.8)
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(data):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def rain_summary(by_month: pd.DataFrame, rainy_amounts: pd.Series, threshold: float) -> Figure:
    """% of rainy hours per local month and the distribution of rainy-hour amounts (log y)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.5))
    ax1.bar(by_month.index, by_month["pct_rainy"], color="tab:blue")
    ax1.set(title=f"Rainy hours (> {threshold:g} mm) by local month", xlabel="month",
            ylabel="% of hours", xticks=range(1, 13))
    ax2.hist(rainy_amounts, bins=50, color="tab:blue")
    ax2.set_yscale("log")
    ax2.set(title=f"Amount in rainy hours (n={len(rainy_amounts)})", xlabel="mm / h",
            ylabel="hours (log)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def seasonal_profiles(prof: dict[str, pd.Series], title: str, ylabel: str) -> Figure:
    """Mean by local hour, day of week and month side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.2), sharey=True)
    specs = [("hour", "local hour", range(0, 24, 3)), ("dow", "day of week", range(7)),
             ("month", "month", range(1, 13))]
    for ax, (key, xlabel, ticks) in zip(axes, specs):
        s = prof[key]
        ax.plot(s.index, s.to_numpy(), marker="o", ms=3)
        ax.set(xlabel=xlabel, xticks=list(ticks))
        if key == "dow":
            ax.set_xticklabels(DOW_LABELS)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def heatmap(table: pd.DataFrame, title: str, cbar_label: str, cmap: str = "viridis",
            xlabel: str = "month", ylabel: str = "local hour", annotate: bool = False,
            center: float | None = None) -> Figure:
    """Annotated-or-plain heatmap of a 2-D table."""
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(9 if table.shape[1] > 8 else 7, 6))
    sns.heatmap(table, cmap=cmap, ax=ax, annot=annotate, fmt=".2f", center=center,
                annot_kws={"size": 7}, cbar_kws={"label": cbar_label})
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.tight_layout()
    return fig


def acf_pacf(s: pd.Series, nlags: int, title: str) -> Figure:
    """ACF and PACF up to ``nlags`` hours, with day markers every 24 h."""
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    x = s.interpolate(limit_direction="both").dropna()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 3.2))
    plot_acf(x, lags=nlags, ax=ax1, markersize=2)
    plot_pacf(x, lags=nlags, ax=ax2, method="ywm", markersize=2)
    for ax, name in ((ax1, "ACF"), (ax2, "PACF")):
        ax.set(title=f"{title} — {name}", xlabel="lag (hours)")
        for day in range(24, nlags + 1, 24):
            ax.axvline(day, color="grey", lw=0.5, ls=":")
    fig.tight_layout()
    return fig


def binned_relationships(panels: dict[str, pd.DataFrame], raw: dict[str, tuple[pd.Series, pd.Series]],
                         ylabel: str) -> Figure:
    """Hexbin of raw points with binned mean (line) and IQR band, one panel per x variable."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8), sharey=True)
    for ax, (xlabel, table) in zip(np.atleast_1d(axes), panels.items()):
        x, y = raw[xlabel]
        ax.hexbin(x, y, gridsize=40, cmap="Greys", mincnt=1, bins="log")
        ax.plot(table["x"], table["mean"], color="tab:red", lw=2, label="binned mean")
        ax.fill_between(table["x"], table["q25"], table["q75"], color="tab:red", alpha=0.2,
                        label="IQR")
        ax.set(xlabel=xlabel)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def wind_rose(table: pd.DataFrame, title: str) -> Figure:
    """Stacked polar bars: share of hours per direction sector, split by speed bin."""
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)  # clockwise, meteorological convention
    theta = np.deg2rad(table.index.to_numpy(dtype=float))
    width = 2 * np.pi / len(table)
    bottom = np.zeros(len(table))
    colors = plt.cm.viridis(np.linspace(0, 1, table.shape[1]))
    for color, col in zip(colors, table.columns):
        ax.bar(theta, table[col].to_numpy(), width=width * 0.95, bottom=bottom, color=color,
               edgecolor="white", lw=0.5, label=f"{col} km/h")
        bottom += table[col].to_numpy()
    ax.set_title(title, pad=20)
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=8, title="speed")
    return fig


def exceedance_bars(table: pd.DataFrame, title: str) -> Figure:
    """Days per year above each alert level, one panel per alert."""
    alerts = list(dict.fromkeys(table["alert"]))
    ncols = 3
    nrows = int(np.ceil(len(alerts) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.4 * nrows), squeeze=False)
    for ax, alert in zip(axes.flat, alerts):
        t = table[table["alert"] == alert].pivot(index="year", columns="rule", values="days")
        t = t[list(dict.fromkeys(table.loc[table["alert"] == alert, "rule"]))]
        t.plot.bar(ax=ax, rot=0, width=0.8)
        ax.set(title=alert, ylabel="days", xlabel="local year")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, axis="y")
    for ax in list(axes.flat)[len(alerts):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def split_plot(s: pd.Series, ranges: pd.DataFrame, title: str, ylabel: str) -> Figure:
    """Series with train/validation/test spans shaded."""
    fig, ax = plt.subplots(figsize=(13, 3.5))
    d = s.resample("D").mean()
    ax.plot(d.index, d.to_numpy(), color="black", lw=0.8, label="daily mean")
    for _, r in ranges.iterrows():
        if pd.isna(r["start"]):
            continue
        ax.axvspan(r["start"], r["end"], color=SPLIT_COLORS.get(r["split"], "grey"), alpha=0.2,
                   label=f"{r['split']} ({r['start']:%Y-%m-%d} .. {r['end']:%Y-%m-%d}, "
                         f"{r['rows']} h)")
    ax.set(title=title, ylabel=ylabel, xlabel="UTC")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    return fig
