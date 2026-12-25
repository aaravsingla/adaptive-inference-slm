"""Make the section 9 plots from saved result files only (no hard-coded numbers).

Usage: python scripts/plot_results.py --split test
Reads <output-dir>/summary.json and evaluations.jsonl; writes PNGs to <output-dir>/plots/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluation.run_evaluation import check_models  # noqa: E402
from src.utils.logging import read_json, read_jsonl  # noqa: E402

STRATS = ["A", "B", "C1", "C2"]
# Fixed categorical order (validated palette, light mode); identity never by colour alone:
# every series is also direct-labelled or named on the axis.
COLORS = {"A": "#2a78d6", "B": "#eb6834", "C1": "#1baf7a", "C2": "#eda100"}
LABELS = {"A": "A: greedy", "B": "B: majority of 4", "C1": "C1: strict agreement", "C2": "C2: early majority"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "legend.frameon": False,
    "savefig.dpi": 150, "savefig.bbox": "tight",
})


def plot_accuracy_vs_tokens(summary: dict, path: Path) -> None:
    n = summary["n_questions"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for s in STRATS:
        m = summary["strategies"][s]
        ax.scatter(m["tokens_total"], 100 * m["accuracy"], s=90, color=COLORS[s], edgecolor="#fcfcfb",
                   linewidth=2, zorder=3, label=LABELS[s])
        ax.annotate(f"{s}  {m['correct']}/{m['n']}", (m["tokens_total"], 100 * m["accuracy"]),
                    xytext=(8, 6), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlabel("Total generated tokens over all questions (tokens)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Accuracy vs. total generated tokens (n = {n} questions; y-axis does not start at 0)", loc="left",
                 fontsize=10)
    ax.set_xlim(left=0)
    ax.margins(x=0.15, y=0.2)
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def plot_token_distribution(evals: list[dict], summary: dict, path: Path) -> None:
    n = summary["n_questions"]
    toks = {s: np.array([r["tokens_charged"] for r in evals if r["strategy"] == s]) for s in STRATS}
    hi = max(t.max() for t in toks.values())
    bins = np.linspace(0, hi + 10, 40)
    fig, axes = plt.subplots(len(STRATS), 1, figsize=(6.4, 7.0), sharex=True, sharey=True)
    for ax, s in zip(axes, STRATS):
        ax.hist(toks[s], bins=bins, color=COLORS[s], edgecolor="#fcfcfb", linewidth=0.8, label=LABELS[s])
        ax.axvline(np.median(toks[s]), color=INK, linewidth=1, linestyle="--")
        ax.text(0.99, 0.85, f"{LABELS[s]}\nmedian {np.median(toks[s]):.1f}, mean {toks[s].mean():.1f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK)
        ax.set_ylabel("Questions")
    axes[0].set_title(f"Generated tokens charged per question (n = {n} questions per strategy)", loc="left")
    axes[-1].set_xlabel("Generated tokens per question (tokens); dashed line = median")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[s]) for s in STRATS]
    fig.legend(handles, [LABELS[s] for s in STRATS], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03),
               fontsize=8.5)
    fig.savefig(path)
    plt.close(fig)


def plot_accuracy_by_category(summary: dict, path: Path) -> None:
    by = summary["by_category"]
    cats = sorted(by["A"])
    x = np.arange(len(cats))
    w = 0.2
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for j, s in enumerate(STRATS):
        vals = [100 * by[s][c]["accuracy"] for c in cats]
        bars = ax.bar(x + (j - 1.5) * w, vals, width=w - 0.02, color=COLORS[s], label=LABELS[s], zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7,
                    color=INK2)
    ax.set_xticks(x, [f"{c.replace('_', ' ')}\n(n = {by['A'][c]['n']})" for c in cats])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Accuracy by task category (n = {summary['n_questions']} questions)", loc="left")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5)
    fig.savefig(path)
    plt.close(fig)


def plot_budget_curve(summary: dict, path: Path) -> None:
    curve = summary["budget_curve"]
    ks = sorted(curve, key=int)
    xs = [int(k) for k in ks]
    ys = [100 * curve[k]["accuracy"] for k in ks]
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    # Markers only: k = 3 was not measured, so no line is drawn between points.
    ax.plot(xs, ys, color=COLORS["B"], linestyle="none", marker="o", markersize=9, zorder=3,
            label="Majority vote over the first k sampled outputs")
    for k, x, y in zip(ks, xs, ys):
        ax.annotate(f"{curve[k]['correct']}/{curve[k]['n']}\n{curve[k]['tokens_mean']:.0f} tokens/question",
                    (x, y), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8.5)
    a = summary["strategies"]["A"]
    ax.axhline(100 * a["accuracy"], color=COLORS["A"], linewidth=1.5, linestyle="--",
               label=f"A: greedy ({a['correct']}/{a['n']})")
    ax.set_xticks(xs)
    ax.set_xlabel("Sample budget k (number of sampled outputs)")
    ax.set_ylabel("Accuracy (%)")
    ax.margins(y=0.3)
    ax.set_title(f"Accuracy vs. sample budget (n = {summary['n_questions']} questions; y-axis does not start at 0)",
                 loc="left", fontsize=10)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["validation", "test"], default="test")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    out = Path(args.output_dir) if args.output_dir else ROOT / "outputs" / args.split
    check_models(out, read_jsonl(out / "generations.jsonl"))
    summary = read_json(out / "summary.json")
    evals = read_jsonl(out / "evaluations.jsonl")
    pdir = out / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    plot_accuracy_vs_tokens(summary, pdir / "accuracy_vs_tokens.png")
    plot_token_distribution(evals, summary, pdir / "token_distribution.png")
    plot_accuracy_by_category(summary, pdir / "accuracy_by_category.png")
    if "budget_curve" in summary:
        plot_budget_curve(summary, pdir / "accuracy_vs_budget.png")
    print("plots written to", pdir)


if __name__ == "__main__":
    main()
