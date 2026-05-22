"""Consolidate every experiment result (XPert + VeloPert) into unified files.

Sources:
- result/result.xlsx                                  -> SDST 5-fold per-fold (TranSiGen/XPert/VeloPert),
                                                         MDMT aggregate (no per-fold XPert)
- benchmarks/logs/SUMMARY_sdst_5fold_clean.md         -> VeloPert SDST per-fold (clean)
- benchmarks/logs/SUMMARY_5fold_clean.md              -> VeloPert MDMT per-fold (clean)
- benchmarks/logs/SUMMARY_dose_generalization_*.md    -> VeloPert dose extrap
- benchmarks/logs/SUMMARY_time_extrapolation_*.md     -> VeloPert time extrap
- logs/xpert_mdmt/{dose_extrap,time_extrap_clean}*.log -> optional raw XPert dose/time logs
- result/extrapolation.csv                            -> full fallback cache for dose/time pairs
- result/consolidated_results.csv                     -> compact fallback for dose/time pairs

Outputs (under result/):
- standard_5fold.csv          : per-fold rows for SDST + MDMT, both models
- extrapolation.csv           : XPert vs VeloPert on dose/time zero-shot + few-10..50
- all_experiments_long.csv    : tidy long form covering both
- EXPERIMENT_ANALYSIS.md      : human-readable summary
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "result"
BENCH = ROOT / "benchmarks" / "logs"
XPERT_LOGS = ROOT / "logs" / "xpert_mdmt"


# ---------- helpers ----------------------------------------------------------

def parse_summary_md(path: Path) -> dict:
    """Pull VeloPert metrics row from a SUMMARY_*.md file."""
    out = {}
    text = path.read_text()
    for line in text.splitlines():
        if "VeloPert @" in line:
            parts = [p.strip() for p in line.split("|") if p.strip()]
            # cols: name, MSE, R2, R2_deg, Pearson, Pearson_deg, Spearman_deg, MMD, Wasserstein
            keys = ["MSE", "R2", "R2_deg", "Pearson", "Pearson_deg",
                    "Spearman_deg", "MMD", "Wasserstein"]
            for k, v in zip(keys, parts[1:]):
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = None
            break
    return out


def parse_xpert_log(path: Path) -> dict:
    """Pull final test metrics from an XPert log (the post-training block)."""
    text = path.read_text()
    out = {}
    for key in ["MSE", "RMSE", "Pearson", "Pearson_deg",
                "R2", "R2_deg", "MMD", "Wasserstein"]:
        m = re.search(rf" - {key}: ([\-\d\.]+)", text)
        if m:
            out[key] = float(m.group(1))
    return out


def parse_5fold_summary(path: Path) -> pd.DataFrame:
    """Parse SUMMARY_sdst_5fold_clean.md / SUMMARY_5fold_clean.md into a DF."""
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("| split_"):
            parts = [p.strip() for p in line.split("|") if p.strip()]
            # split, MSE, R2, R2_deg, Pearson, Pearson_deg, Spearman_deg, Wasserstein
            rows.append({
                "split": parts[0],
                "MSE": float(parts[1]),
                "R2": float(parts[2]),
                "R2_deg": float(parts[3]),
                "Pearson": float(parts[4]),
                "Pearson_deg": float(parts[5]),
                "Spearman_deg": float(parts[6]),
                "Wasserstein": float(parts[7]),
            })
    return pd.DataFrame(rows)


# ---------- 1. STANDARD 5-FOLD -----------------------------------------------

def build_standard_5fold() -> pd.DataFrame:
    rows = []

    # VeloPert per-fold from SUMMARY md (clean recompute).
    for benchmark, md in [("MDMT", BENCH / "SUMMARY_5fold_clean.md"),
                          ("SDST", BENCH / "SUMMARY_sdst_5fold_clean.md")]:
        df = parse_5fold_summary(md)
        for _, r in df.iterrows():
            rows.append({
                "benchmark": benchmark, "model": "VeloPert", "split": r["split"],
                "MSE": r["MSE"], "R2": r["R2"], "R2_deg": r["R2_deg"],
                "Pearson": r["Pearson"], "Pearson_deg": r["Pearson_deg"],
                "Spearman_deg": r["Spearman_deg"], "Wasserstein": r["Wasserstein"],
                "MMD": None, "source": md.name,
            })

    # XPert + TranSiGen per-fold for SDST from result.xlsx.
    xl = pd.ExcelFile(RESULT / "result.xlsx")
    sdst = xl.parse("sdst")
    # Build long pivot: (metric, fold) -> value per model.
    # First fill-forward Metric Type and Metric.
    sdst = sdst.rename(columns={"Unnamed: 4": "XPert", "Unnamed: 5": "VeloPert"})
    sdst["Metric Type"] = sdst["Metric Type"].ffill()
    sdst["Metric"] = sdst["Metric"].ffill()
    # Drop header row (first row containing column names like 'TranSiGen').
    body = sdst.dropna(subset=["Fold"]).copy()
    body["Fold"] = body["Fold"].astype(int).astype(str)

    metric_map = {
        "Pearson": "Pearson", "Spearman": "Spearman_deg",  # spearman in xlsx is degree-space
        "Pos P@20": "Pos_P@20", "Neg P@20": "Neg_P@20",
        "R2": "R2_deg", "RMSE": "RMSE", "MAE": "MAE",
        "Wasserstein": "Wasserstein", "MMD": "MMD",
    }

    def collect(model_col: str, model_name: str):
        per_fold: dict[str, dict] = {}
        for _, r in body.iterrows():
            metric = metric_map.get(r["Metric"])
            if metric is None:
                continue
            fold = f"split_{r['Fold']}"
            per_fold.setdefault(fold, {"split": fold})[metric] = float(r[model_col])
        for fold, vals in per_fold.items():
            rows.append({
                "benchmark": "SDST", "model": model_name,
                "split": fold,
                "MSE": None, "R2": None,
                "R2_deg": vals.get("R2_deg"),
                "Pearson": vals.get("Pearson"),
                "Pearson_deg": None,  # xlsx Pearson is whole-vector, not deg-space
                "Spearman_deg": vals.get("Spearman_deg"),
                "Wasserstein": vals.get("Wasserstein"),
                "MMD": vals.get("MMD"),
                "source": "result.xlsx::sdst",
            })

    collect("l1000_sdst", "TranSiGen")
    collect("XPert", "XPert")
    # VeloPert SDST also present in xlsx; we already used the clean SUMMARY for
    # VeloPert (slightly different recompute). Skip duplicate.

    # MDMT XPert + TranSiGen aggregate (xlsx only has averages -> store as 'avg').
    mdmt = xl.parse("mdmt").rename(
        columns={"l1000_mdmt": "Metric"}).dropna(subset=["Metric"])
    name_to_col = {"TranSiGen": "TranSiGen", "XPert": "XPert",
                   "VeloPert(ours)": "VeloPert"}
    metric_xlsx = {"R2": "R2_deg", "Pearson": "Pearson",
                   "Spearman": "Spearman_deg",
                   "Pos P@20": "Pos_P@20", "Neg P@20": "Neg_P@20",
                   "Pos P@50": "Pos_P@50", "Neg P@50": "Neg_P@50",
                   "MMD": "MMD", "Wasserstein": "Wasserstein",
                   "MSE": "MSE", "RMSE": "RMSE", "MAE": "MAE"}
    for model_xlsx_col, model_name in name_to_col.items():
        if model_name == "VeloPert":
            continue  # per-fold above already covers it
        agg = {"benchmark": "MDMT", "model": model_name, "split": "avg",
               "source": "result.xlsx::mdmt"}
        for _, r in mdmt.iterrows():
            key = metric_xlsx.get(r["Metric"])
            if key:
                agg[key] = float(r[model_xlsx_col])
        rows.append(agg)

    return pd.DataFrame(rows)


# ---------- 2. EXTRAPOLATION (dose + time) -----------------------------------


def write_comparison_chart(ext: pd.DataFrame) -> None:
    """Write the compact VeloPert-vs-XPert R2_deg comparison chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:  # plotting is optional in headless/minimal envs
        print(f"Skipping comparison chart: {exc}")
        return

    def values(axis: str, regimes: list[str], model: str) -> list[float]:
        out = []
        for regime in regimes:
            row = ext[(ext.axis == axis) & (ext.regime == regime) & (ext.model == model)]
            out.append(float(row.iloc[0].R2_deg) if not row.empty else float("nan"))
        return out

    panels = [
        ("dose", ["zero-shot", "few-10%", "few-20%", "few-30%", "few-40%", "few-50%"],
         "Dose extrapolation"),
        ("time", ["zero-shot", "few-10%", "few-20%", "few-30%", "few-40%", "few-50%"],
         "Time extrapolation"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    width = 0.35
    for ax, (axis, regimes, title) in zip(axes, panels):
        x = np.arange(len(regimes))
        vp = values(axis, regimes, "VeloPert")
        xp = values(axis, regimes, "XPert")
        ax.bar(x - width / 2, vp, width, label="VeloPert", color="#1f77b4")
        ax.bar(x + width / 2, xp, width, label="XPert", color="#ff7f0e")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel("R2_deg")
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=40, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()
    fig.tight_layout()
    out = RESULT / "comparison_charts.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)

def build_extrapolation() -> pd.DataFrame:
    settings = [
        # name, velopert_summary_md, xpert_log
        ("dose", "zero-shot",  "SUMMARY_dose_generalization_dose_extrap.md",        "dose_extrap.log"),
        ("dose", "few-10%",    None,                                                "dose_extrap_few_10.log"),
        ("dose", "few-20%",    "SUMMARY_dose_generalization_dose_extrap_few_20.md", "dose_extrap_few_20.log"),
        ("dose", "few-30%",    None,                                                "dose_extrap_few_30.log"),
        ("dose", "few-40%",    None,                                                "dose_extrap_few_40.log"),
        ("dose", "few-50%",    None,                                                "dose_extrap_few_50.log"),
        ("time", "zero-shot",  None,                                                "time_extrap_clean.log"),
        ("time", "few-10%",    None,                                                "time_extrap_clean_few_10.log"),
        ("time", "few-20%",    "SUMMARY_time_extrapolation_time_extrap_clean_few_20.md", "time_extrap_clean_few_20.log"),
        ("time", "few-30%",    "SUMMARY_time_extrapolation_time_extrap_clean_few_30.md", "time_extrap_clean_few_30.log"),
        ("time", "few-40%",    "SUMMARY_time_extrapolation_time_extrap_clean_few_40.md", "time_extrap_clean_few_40.log"),
        ("time", "few-50%",    "SUMMARY_time_extrapolation_time_extrap_clean_few_50.md", "time_extrap_clean_few_50.log"),
    ]

    # Fall back in two layers for rows without a SUMMARY_md / raw log:
    # 1) result/extrapolation.csv, which may contain full cached metrics.
    # 2) result/consolidated_results.csv, the compact hand-verified table.
    full_fallback = {}
    existing_ext = RESULT / "extrapolation.csv"
    if existing_ext.exists():
        prev = pd.read_csv(existing_ext)
        for _, r in prev.iterrows():
            full_fallback[(r["axis"], r["regime"], r["model"])] = {
                k: r[k] for k in prev.columns if pd.notna(r[k])
            }

    fallback = pd.read_csv(RESULT / "consolidated_results.csv")
    fallback_lookup = {}
    for _, r in fallback.iterrows():
        # 'Dose zero-shot' -> ('dose','zero-shot')
        kind, _, regime = r["Setting"].partition(" ")
        fallback_lookup[(kind.lower(), regime)] = r

    def cached_or_compact(kind: str, regime: str, model: str) -> dict:
        cached = full_fallback.get((kind, regime, model))
        if cached:
            cached = dict(cached)
            cached["source"] = "extrapolation.csv"
            return cached
        fb = fallback_lookup[(kind, regime)]
        if model == "VeloPert":
            return {
                "axis": kind, "regime": regime, "model": model,
                "R2_deg": fb["VP_R2_deg"],
                "Pearson_deg": fb["VP_Pearson_deg"],
                "source": "consolidated_results.csv",
            }
        return {
            "axis": kind, "regime": regime, "model": model,
            "R2_deg": fb["XP_R2_deg"],
            "Pearson_deg": fb["XP_Pearson_deg"],
            "source": "consolidated_results.csv",
        }

    rows = []
    for kind, regime, vp_md, xp_log in settings:
        # VeloPert row.
        if vp_md and (BENCH / vp_md).exists():
            vp = parse_summary_md(BENCH / vp_md)
            rows.append({"axis": kind, "regime": regime, "model": "VeloPert",
                         **vp, "source": vp_md})
        else:
            rows.append(cached_or_compact(kind, regime, "VeloPert"))
        # XPert row.
        if (XPERT_LOGS / xp_log).exists():
            xp = parse_xpert_log(XPERT_LOGS / xp_log)
            rows.append({"axis": kind, "regime": regime, "model": "XPert",
                         **xp, "source": xp_log})
        else:
            rows.append(cached_or_compact(kind, regime, "XPert"))
    return pd.DataFrame(rows)


# ---------- write outputs ----------------------------------------------------

def main():
    std = build_standard_5fold()
    ext = build_extrapolation()

    std.to_csv(RESULT / "standard_5fold.csv", index=False)
    ext.to_csv(RESULT / "extrapolation.csv", index=False)
    write_comparison_chart(ext)

    # Long-form combined.
    long_rows = []
    for _, r in std.iterrows():
        for m in ["MSE", "R2", "R2_deg", "Pearson", "Pearson_deg",
                  "Spearman_deg", "Wasserstein", "MMD"]:
            v = r.get(m)
            if pd.notna(v) and v is not None:
                long_rows.append({"experiment_type": f"standard_{r['benchmark']}",
                                  "split": r["split"], "model": r["model"],
                                  "metric": m, "value": v})
    for _, r in ext.iterrows():
        for m in ["MSE", "R2", "R2_deg", "Pearson", "Pearson_deg",
                  "Spearman_deg", "Wasserstein", "MMD"]:
            v = r.get(m)
            if pd.notna(v) and v is not None:
                long_rows.append({"experiment_type": f"{r['axis']}_extrap",
                                  "split": r["regime"], "model": r["model"],
                                  "metric": m, "value": v})
    pd.DataFrame(long_rows).to_csv(RESULT / "all_experiments_long.csv", index=False)

    # ---------- markdown summary ----------------------------------------------
    out = ["# VeloPert Experiment Analysis (Consolidated)\n",
           "Sources: `result/result.xlsx`, `benchmarks/logs/SUMMARY_*.md`, "
           "optional `logs/xpert_mdmt/*.log`, "
           "`result/extrapolation.csv`, and "
           "`result/consolidated_results.csv`.\n",
           "Metric of interest: **R²_deg** (degree-space R²); predict-control "
           "baseline ≈ 0.\n"]

    # SDST per-fold table.
    out.append("## 1. L1000 SDST — 5-fold cold-cell\n")
    out.append("| Split | TranSiGen R²_deg | XPert R²_deg | VeloPert R²_deg |")
    out.append("|---|---|---|---|")
    pivot = (std[std.benchmark == "SDST"]
             .pivot_table(index="split", columns="model", values="R2_deg"))
    for split in sorted(pivot.index):
        out.append(f"| {split} | {pivot.loc[split].get('TranSiGen', float('nan')):.4f} "
                   f"| {pivot.loc[split].get('XPert', float('nan')):.4f} "
                   f"| {pivot.loc[split].get('VeloPert', float('nan')):.4f} |")
    avg = pivot.mean()
    std_ = pivot.std()
    out.append(f"| **mean ± std** | {avg.get('TranSiGen'):.4f} ± {std_.get('TranSiGen'):.4f} "
               f"| {avg.get('XPert'):.4f} ± {std_.get('XPert'):.4f} "
               f"| {avg.get('VeloPert'):.4f} ± {std_.get('VeloPert'):.4f} |\n")

    # MDMT.
    out.append("## 2. L1000 MDMT — 5-fold cold-cell\n")
    out.append("VeloPert: per-fold from clean recompute. "
               "TranSiGen / XPert: only aggregate available in `result.xlsx` "
               "(no per-fold). Per-fold XPert MDMT is the one outstanding gap.\n")
    vp_mdmt = std[(std.benchmark == "MDMT") & (std.model == "VeloPert")]
    out.append("| Split | VeloPert R²_deg | VeloPert Pearson_deg | VeloPert Wasserstein |")
    out.append("|---|---|---|---|")
    for _, r in vp_mdmt.iterrows():
        out.append(f"| {r['split']} | {r['R2_deg']:.4f} "
                   f"| {r['Pearson_deg']:.4f} | {r['Wasserstein']:.4f} |")
    out.append(f"| **mean ± std** | {vp_mdmt['R2_deg'].mean():.4f} ± "
               f"{vp_mdmt['R2_deg'].std():.4f} "
               f"| {vp_mdmt['Pearson_deg'].mean():.4f} | "
               f"{vp_mdmt['Wasserstein'].mean():.4f} |\n")
    out.append("**Aggregate (single-number) from `result.xlsx::mdmt`**:\n")
    out.append("| Model | R²_deg | Pearson | MMD | Wasserstein |")
    out.append("|---|---|---|---|---|")
    for _, r in std[(std.benchmark == "MDMT") & (std.split == "avg")].iterrows():
        out.append(f"| {r['model']} | {r['R2_deg']:.4f} | {r['Pearson']:.4f} "
                   f"| {r['MMD']:.4f} | {r['Wasserstein']:.4f} |")
    out.append("")

    # Extrapolation.
    out.append("## 3. Dose extrapolation (held-out high doses)\n")
    out.append("| Regime | VeloPert R²_deg | XPert R²_deg | Gap (V−X) | "
               "VeloPert Pearson_deg | XPert Pearson_deg |")
    out.append("|---|---|---|---|---|---|")
    dose = ext[ext.axis == "dose"]
    for regime in ["zero-shot", "few-10%", "few-20%", "few-30%", "few-40%", "few-50%"]:
        v = dose[(dose.regime == regime) & (dose.model == "VeloPert")].iloc[0]
        x = dose[(dose.regime == regime) & (dose.model == "XPert")].iloc[0]
        out.append(f"| {regime} | {v.R2_deg:.4f} | {x.R2_deg:.4f} "
                   f"| {v.R2_deg - x.R2_deg:+.4f} "
                   f"| {v.Pearson_deg:.4f} | {x.Pearson_deg:.4f} |")
    out.append("")

    out.append("## 4. Time extrapolation (held-out 24h)\n")
    out.append("| Regime | VeloPert R²_deg | XPert R²_deg | Gap (V−X) | "
               "VeloPert Pearson_deg | XPert Pearson_deg |")
    out.append("|---|---|---|---|---|---|")
    time = ext[ext.axis == "time"]
    for regime in ["zero-shot", "few-10%", "few-20%", "few-30%", "few-40%", "few-50%"]:
        v = time[(time.regime == regime) & (time.model == "VeloPert")].iloc[0]
        x = time[(time.regime == regime) & (time.model == "XPert")].iloc[0]
        out.append(f"| {regime} | {v.R2_deg:.4f} | {x.R2_deg:.4f} "
                   f"| {v.R2_deg - x.R2_deg:+.4f} "
                   f"| {v.Pearson_deg:.4f} | {x.Pearson_deg:.4f} |")
    out.append("")

    out.append("## 5. Outstanding gap\n")
    out.append("- **XPert MDMT 5-fold per-fold**: only aggregate available in "
               "`result.xlsx`. To enable paired statistics vs VeloPert MDMT, "
               "run `python run_xpert_mdmt.py --split split_{1..5}` and re-run "
               "this script.\n")

    (RESULT / "EXPERIMENT_ANALYSIS.md").write_text("\n".join(out))
    print("Wrote:")
    for f in ["standard_5fold.csv", "extrapolation.csv",
              "all_experiments_long.csv", "EXPERIMENT_ANALYSIS.md",
              "comparison_charts.png"]:
        print(f"  {RESULT / f}")


if __name__ == "__main__":
    main()
