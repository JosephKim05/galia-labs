"""Galia Labs: chart trainer results from results/trainer_log.csv.

Makes two images:
  results/progress.png - three panels per session:
    1. Detection rate (hits / targets), labeled by level.
    2. False clicks per image.
    3. Seconds per target found (lower = faster search).
  results/by_level.png - detection rate at each difficulty level
    (0 = clear, 3 = heavy fog/dark/blur, 4 = camera noise), all sessions pooled.

Usage:
  python src/results_chart.py
  python src/results_chart.py --name joseph      # one trainee only
  python src/results_chart.py --show             # also open a window
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd


def summarize(df):
    """One row per session + level, with the three scores."""
    g = df.groupby(["session", "level"], sort=True).agg(
        images=("image", "count"),
        targets=("targets", "sum"),
        hits=("hits", "sum"),
        false_clicks=("false_clicks", "sum"),
        seconds=("seconds", "sum"),
    ).reset_index()
    g["detection_rate"] = g["hits"] / g["targets"].where(g["targets"] > 0)
    g["false_per_image"] = g["false_clicks"] / g["images"]
    g["sec_per_hit"] = g["seconds"] / g["hits"].where(g["hits"] > 0)
    return g


def summarize_levels(df):
    """One row per difficulty level, all sessions pooled."""
    g = df.groupby("level", sort=True).agg(
        images=("image", "count"),
        targets=("targets", "sum"),
        hits=("hits", "sum"),
        false_clicks=("false_clicks", "sum"),
    ).reset_index()
    g["detection_rate"] = g["hits"] / g["targets"].where(g["targets"] > 0)
    g["false_per_image"] = g["false_clicks"] / g["images"]
    return g


def plot_levels(lv, out, title):
    import matplotlib.pyplot as plt

    names = {0: "0 clear", 1: "1 light", 2: "2 medium", 3: "3 heavy", 4: "4 noise"}
    labels = [names.get(l, str(l)) for l in lv["level"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, lv["detection_rate"].fillna(0), color="#2a6f97")
    for b, rate, n in zip(bars, lv["detection_rate"], lv["targets"]):
        txt = f"{rate:.0%}\n(n={n})" if rate == rate else f"n={n}"
        ax.annotate(txt, (b.get_x() + b.get_width() / 2, b.get_height()),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=9)
    ax.set_ylim(0, 1.2)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Difficulty level (1-3: fog / dark / blur; 4: camera noise)")
    ax.set_ylabel("Detection rate")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot(g, out, title, show=False):
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{s}\nL{lv}" for s, lv in zip(g["session"], g["level"])]
    x = range(len(g))
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    panels = [
        ("detection_rate", "Detection rate", True),
        ("false_per_image", "False clicks per image", False),
        ("sec_per_hit", "Seconds per target found", False),
    ]
    for ax, (col, name, pct) in zip(axes, panels):
        ax.plot(x, g[col], marker="o", color="#2a6f97")
        for xi, v in zip(x, g[col]):
            if pd.notna(v):
                ax.annotate(f"{v:.0%}" if pct else f"{v:.1f}", (xi, v),
                            textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=8)
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
        ax.margins(x=0.08, y=0.2)
        if pct:
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[-1].set_xticks(list(x))
    axes[-1].set_xticklabels(labels, fontsize=8)
    axes[0].set_title(title)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="results/trainer_log.csv")
    ap.add_argument("--out", default="results/progress.png")
    ap.add_argument("--name", default=None, help="only this trainee")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    log = Path(args.log)
    if not log.exists():
        raise SystemExit(f"No log at {log}. Play a round of trainer_v0.py first.")
    df = pd.read_csv(log)
    if args.name:
        df = df[df["name"] == args.name]
    if df.empty:
        raise SystemExit("No rows to chart.")

    g = summarize(df)
    who = args.name or "all trainees"
    plot(g, Path(args.out), f"Galia trainer results ({who})", args.show)

    lv = summarize_levels(df)
    lv_out = Path(args.out).with_name("by_level.png")
    plot_levels(lv, lv_out, f"Detection rate by difficulty ({who})")

    total = df["hits"].sum() / max(df["targets"].sum(), 1)
    print(g[["session", "level", "images", "detection_rate",
             "false_per_image", "sec_per_hit"]].round(2).to_string(index=False))
    print("\nBy difficulty level:")
    print(lv[["level", "images", "targets", "detection_rate",
              "false_per_image"]].round(2).to_string(index=False))
    if lv["level"].nunique() < 2:
        print("Only one level played so far. Try: python src/trainer_v0.py --level 2")
    print(f"\nOverall detection rate: {total:.0%}")
    print(f"Charts saved to {args.out} and {lv_out}")


if __name__ == "__main__":
    main()
