"""Render publication figures from the archived service study, without running policies."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "article" / "figures"
DATA = ROOT / "data" / "sqd" / "lucj"
STUDY = ROOT / "results" / "study"
INK = "#132d40"
GRAY = "#6a737a"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.labelpad": 2,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "service",
    }
)


def source(name):
    return pd.read_csv(STUDY / f"quota_{name}.csv")


def export(fig, name):
    for suffix in ["pdf", "svg"]:
        fig.savefig(OUT / f"{name}.{suffix}", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def heterogeneity():
    data = pd.concat(pd.read_csv(DATA / f"trial{k}.csv") for k in [11, 12, 13])
    distinct = np.sort(data.unique.to_numpy())
    assert len(data) == 92 and sum(distinct < 2000) == 36
    fig, ax = plt.subplots(figsize=(3.09, 1.37))
    rank = np.arange(1, 93)
    ax.bar(rank, distinct, width=1.0, color=np.where(distinct < 2000, GRAY, INK))
    ax.axhline(2000, color="k", lw=0.85, ls="--")
    ax.annotate(
        "Target 2,000",
        (21, 2000),
        (5, 17200),
        arrowprops={"arrowstyle": "->", "lw": 0.7, "shrinkB": 1.6},
    )
    ax.text(3, 43100, "36 below target\nafter 1.5 million shots")
    ax.set(
        xlim=(0, 93),
        ylim=(0, 56000),
        xticks=[1, 18, 36, 54, 72, 92],
        xlabel="Held-out requests by increasing yield",
        ylabel="Distinct valid strings",
        yticks=[0, 20000, 40000],
        yticklabels=["0", "20,000", "40,000"],
    )
    export(fig, "yield")


def opening():
    data = source("initial_summary").query("target == 2000")
    fig, axes = plt.subplots(1, 2, figsize=(3.13, 1.49), gridspec_kw={"wspace": 0.26})
    for ax, (base, block) in zip(axes, data.groupby("base")):
        assert list(block.initial_us[:3]) == [0, 1999999, 2000000]
        ax.grid(axis="y", color=".88", linewidth=0.45)
        for field, mark, color in [
            ("best", "o-", INK),
            ("filled", "s--", "k"),
            ("once", "^:", GRAY),
        ]:
            ax.plot(
                np.arange(7),
                block[field],
                mark,
                color=color,
                lw=1.0,
                ms=3.4,
                markerfacecolor="white" if field != "filled" else "k",
                markeredgewidth=0.8,
            )
        ax.set_xticks(np.arange(7), ["0", r"$2^{-}$", "2", "4", "6", "8", "12"])
        ax.set_title(f"{base:,} shots", fontsize=8, pad=3)
        ax.set_yticks([12, 15, 18, 21] if base == 100000 else [30, 31, 32, 33, 34])
        ax.set_xlim(-0.25, 6.25)
    axes[0].set_ylabel("Completions")
    fig.text(0.52, -0.12, "Initial credit per stream (s)", ha="center")
    fig.legend(
        axes[0].lines,
        ["Feedback bound", "Online", "One launch"],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.36),
        handlelength=1.4,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    export(fig, "credit")


def layouts():
    data = source("batch_mix_summary")
    order = ["archive", "random", "interleaved", "chemistry", "width"]
    names = ["Archive", "Random", "Interleaved", "Chemistry", "Width"]
    fig, axes = plt.subplots(1, 2, figsize=(2.83, 1.47), sharey=True, gridspec_kw={"wspace": 0.18})
    y = np.arange(len(order))
    for ax, (base, group) in zip(axes, data.groupby("base")):
        items = group.pivot(index="layout", columns="method", values="growth_pct").loc[order]
        for j, (method, name, color) in enumerate(
            [("primary", "Online", INK), ("greedy", "Spend now", "#b3b9bd")]
        ):
            ax.barh(y + (j - 0.5) * 0.34, items[method], 0.33, label=name, color=color)
        ax.set_yticks(y, names)
        ax.set_title(f"{base:,} shots", fontsize=8, pad=3)
        ax.set_xticks([0, 25, 50] if base == 100000 else [0, 7, 14])
        ax.grid(axis="x", color=".88", linewidth=0.5)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.text(0.52, -0.10, "Completion gain over fixed service (%)", ha="center")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.52, -0.37),
        ncol=2,
        columnspacing=1.3,
        handlelength=1.35,
    )
    export(fig, "layouts")


def fees():
    trials = source("stream_prices_summary")
    flat = trials.query('method == "renew" and fees == 1 and lower_us == 350 and upper_us == 350')
    fig, axes = plt.subplots(1, 2, figsize=(3.10, 1.4), gridspec_kw={"wspace": 0.39})
    for ax, (base, rows) in zip(axes, flat.groupby("base")):
        points = rows.sort_values("fee_s")
        assert list(points.fee_s) == [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
        ax.grid(axis="y", color=".88", linewidth=0.45)
        ax.plot(points.fee_s, points.filled, "o-", color=INK, lw=1.0, ms=3, label="Keep one fee")
        ax.plot(
            points.fee_s,
            points.greedy_upper,
            "s--",
            color="black",
            markerfacecolor="white",
            ms=3,
            markeredgewidth=0.85,
            lw=1.0,
            label="Spend now with repair",
        )
        ax.set_title(f"{base:,} shots", fontsize=8, pad=3)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_yticks([40, 44, 48, 52] if base == 100000 else [92, 96, 100, 104])
    axes[0].set_ylabel("Completions")
    fig.text(0.52, -0.12, "Charge per launch (s)", ha="center")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.52, -0.39),
        ncol=2,
        handlelength=1.2,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    export(fig, "fees")


def turnaround():
    data = source("break_even").query('method != "capped"')
    fig, axes = plt.subplots(1, 2, figsize=(3.11, 1.48), gridspec_kw={"wspace": 0.44})
    for ax, (base, block) in zip(axes, data.groupby("base")):
        delay = np.array([0, 16 if base == 100000 else 100])
        ax.axhline(0, color=".55", lw=0.6)
        for row in block.sort_values("method", ascending=False).itertuples():
            saved = row.savings_zero_wait_s - delay * row.extra_jobs
            np.testing.assert_allclose(row.break_even_s, row.savings_zero_wait_s / row.extra_jobs)
            online = row.method == "primary"
            ax.plot(
                delay,
                saved,
                "-" if online else "--",
                color=INK if online else "black",
                label="Online" if online else "With delay reserve",
                lw=1.45 if online else 0.95,
            )
        ax.set_title(f"{base:,} shots", fontsize=8, pad=3)
        ax.set_xlim(0, delay[-1])
        ax.set_xticks([0, 8, 16] if base == 100000 else [0, 50, 100])
        ax.set_yticks([-150, -100, -50, 0, 50] if base == 100000 else [-200, 0, 200, 400, 600])
    axes[0].set_ylabel("Time saved (s)")
    fig.text(0.52, -0.12, "Mean delay per additional launch (s)", ha="center")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.52, -0.38),
        ncol=2,
        columnspacing=1.2,
        handletextpad=0.55,
    )
    export(fig, "delay")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    heterogeneity()
    opening()
    layouts()
    fees()
    turnaround()
