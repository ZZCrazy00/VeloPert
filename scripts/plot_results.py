"""VeloPert vs XPert — R2_deg on the generalization settings where the
continuous-time/dose model wins. Source numbers: benchmarks/RESULTS.md.
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/zhouzhecheng_cluster/project/VeloPert/benchmarks/figures/fig_results_bar.png"

labels   = ["Dose\n(zero-shot)", "Time\nfew-10%", "Time\nfew-20%",
            "Time\nfew-30%", "Time\nfew-40%", "Time\nfew-50%"]
velopert = [0.306, 0.096, 0.275, 0.362, 0.422, 0.452]
xpert    = [0.246, 0.072, 0.094, 0.121, 0.134, 0.159]


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 5.4))

    b1 = ax.bar(x - w/2, velopert, w, label="VeloPert (ours)", color="#1f77b4")
    b2 = ax.bar(x + w/2, xpert, w, label="XPert (static SOTA)", color="#d62728")
    for b in (b1, b2):
        ax.bar_label(b, fmt="%.3f", fontsize=9, padding=2)

    ax.set_ylabel("R²_deg  (higher = better)", fontsize=12)
    ax.set_title("VeloPert vs XPert — continuous time/dose generalization",
                 fontsize=13)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 0.52)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=11, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"  -> {OUT}")


if __name__ == "__main__":
    main()
