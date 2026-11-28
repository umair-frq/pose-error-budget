"""Figure 2: share of failing objects (5 deg 2 cm) caused by rotation only, translation only, or both, per category and method.

The number above each bar is the count of failing objects (n_failing). Reads table2_error_budget.csv (match_iou 0.1, 5 deg 2 cm) from --out-dir and
writes fig2_error_budget.pdf and .png to --figures-dir."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

from peb.config import make_parser
from peb.data import METHODS
from peb.scoring import CATEGORIES

COLORS = ["#8FAADC", "#F4B183", "#D9D9D9"]
LABELS = ["rotation only", "translation only", "both"]


def main() -> None:
    plt.switch_backend("Agg")
    parser = make_parser(__doc__)
    parser.add_argument("--figures-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    args = parser.parse_args()
    budget, failing = {}, {}
    for r in csv.DictReader(open(args.out_dir / "table2_error_budget.csv")):
        if float(r["match_iou"]) == 0.1 and float(r["rotation_limit_deg"]) == 5 and float(r["translation_limit_cm"]) == 2:
            n = int(r["n_failing"])
            failing[(r["method"], r["category"])] = n
            budget[(r["method"], r["category"])] = [int(r["rotation_only"]) / n, int(r["translation_only"]) / n, int(r["both"]) / n]
    categories = CATEGORIES[1:]
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    width = 0.15
    for ci, category in enumerate(categories):
        for mi, method in enumerate(METHODS):
            x = ci + (mi - 2) * (width + 0.02)
            bottom = 0
            for k in range(3):
                value = budget[(method, category)][k]
                ax.bar(x, value, width, bottom=bottom, color=COLORS[k], edgecolor="white", linewidth=0.4, label=LABELS[k] if ci == 0 and mi == 0 else None)
                bottom += value
            ax.text(x, 1.015, f"{failing[(method, category)]}", ha="center", va="bottom", fontsize=7, rotation=90)
            ax.text(x, -0.025, method[0], ha="center", va="top", fontsize=7, fontweight="bold")
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories)
    ax.tick_params(axis="x", pad=13, length=0, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylabel("share of failing objects", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.2), frameon=False, fontsize=8, handlelength=2.0, columnspacing=2.0)
    fig.text(0.99, 0.0, "C = CleanPose, A = AG-Pose, D = DPDN, H = HS-Pose, M = MH6D; number above a bar = failing objects n", ha="right", va="bottom", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figures_dir / "fig2_error_budget.pdf", dpi=300)
    fig.savefig(args.figures_dir / "fig2_error_budget.png", dpi=300)


if __name__ == "__main__":
    main()
