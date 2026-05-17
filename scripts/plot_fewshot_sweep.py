"""Publication figure: few-shot temporal-horizon generalization.

R2_deg on the held-out 24h time point vs the fraction of 24h samples
allowed into training, for VeloPert (continuous-time Neural ODE) vs XPert
(static, time-agnostic SOTA). Same clean 3-timepoint split for both.

Numbers are the final test R2_deg from:
  benchmarks/logs/run_A1{fix,_few*}_train.out      (VeloPert)
  benchmarks/logs/run_xpert_time{0,few*}.out       (XPert)
Reproduce with scripts/eval_time_extrapolation.py / run_xpert_mdmt.py.
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/zhouzhecheng_cluster/project/VeloPert/benchmarks/figures/fig_fewshot_time_sweep.png"

pct      = [0,      5,      10,     20,     30,     40,     50]
velopert = [-0.289, -0.094, 0.096,  0.275,  0.362,  0.422,  0.452]
xpert_p  = [0,      10,     20,     30,     40,     50]
xpert    = [0.053,  0.072,  0.094,  0.121,  0.134,  0.159]


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.4))

    ax.axhline(0.0, color="#888", ls="--", lw=1,
               label="NoChange / predict-control (R²_deg ≈ 0)")

    ax.plot(pct, velopert, "o-", color="#1f77b4", lw=2.4, ms=8,
            label="VeloPert (continuous-time ODE, ours)")
    ax.plot(xpert_p, xpert, "s-", color="#d62728", lw=2.4, ms=8,
            label="XPert (static, time-agnostic SOTA)")

    # crossover band (VeloPert overtakes XPert between 5% and 10%)
    ax.axvspan(5, 10, color="#ffe9b3", alpha=0.6, zorder=0)
    ax.annotate("crossover ≈ 8%\n(VeloPert overtakes XPert)",
                xy=(9, 0.05), xytext=(14, -0.18),
                arrowprops=dict(arrowstyle="->", color="#555"),
                fontsize=10, color="#333")

    # widening gap annotation at 50%
    ax.annotate("", xy=(50, 0.452), xytext=(50, 0.159),
                arrowprops=dict(arrowstyle="<->", color="#2ca02c", lw=1.8))
    ax.text(46.5, 0.30, "+0.29\ngap", color="#2ca02c", fontsize=10,
            ha="right", fontweight="bold")

    ax.set_xlabel("% of target-horizon (24h) samples in training", fontsize=12)
    ax.set_ylabel("R²_deg on held-out 24h  (higher = better)", fontsize=12)
    ax.set_title("Few-shot continuous-time generalization\n"
                 "VeloPert is far more data-efficient than the static SOTA",
                 fontsize=13)
    ax.set_xticks(pct)
    ax.set_ylim(-0.35, 0.52)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"  -> {OUT}")


if __name__ == "__main__":
    main()
