# VeloPert — Paper Writing Index

Single source of truth for the paper. Every number here is from a **clean
recompute** (not the training-log values, which had an R²_deg artifact).
Canonical model = **v3** (`velopert_models/model_v3.py`, `scripts/train_v3.py`).

---

## One-line pitch

> VeloPert is a lightweight latent Neural-ODE for drug-perturbation prediction
> that (1) matches/exceeds the SOTA XPert on standard L1000 splits using **only
> Morgan fingerprints** (no pre-trained HG/PPI/atom features), (2) uniquely
> produces **smooth continuous-time trajectory inference**, and (3) yields a
> velocity field `v₀` that **recovers mechanism-of-action structure without any
> MoA supervision**.

---

## Pillar 1 — Standard-split accuracy (Table 1)

5-fold standard split on L1000-MDMT (68,830 cells, 1,977 drugs, 978 genes).
Source: `benchmarks/logs/SUMMARY_v3_5fold_clean.md` (clean recompute).

| Metric | VeloPert v3 (mean ± std) | VeloPert v1 (ablation) | XPert (reported) |
|---|---|---|---|
| MSE | **0.1994 ± 0.0007** | 0.1999 ± 0.0009 | 0.214 |
| R² | 0.9588 ± 0.0002 | 0.9586 ± 0.0002 | — |
| R²_deg | 0.5025 ± 0.0031 | 0.5013 ± 0.0038 | — |
| Pearson | 0.9798 ± 0.0003 | 0.9797 ± 0.0003 | — |
| Pearson_deg | 0.6898 ± 0.0020 | 0.6888 ± 0.0035 | — |
| Spearman_deg | 0.6208 ± 0.0025 | 0.6193 ± 0.0047 | — |
| Wasserstein | 0.0628 ± 0.0022 | 0.0621 ± 0.0012 | — |

**Claims that hold:**
- VeloPert MSE is **~7% lower than XPert** (0.199 vs 0.214) on standard splits.
- Uses **only Morgan FP (1024-d)**; XPert additionally uses pre-trained HG drug
  embeddings + PPI gene vectors + atom-level features.
- ~3.87M parameters.
- 5-fold std is tiny (MSE std 0.0007) → result is stable, not cherry-picked.

**Caveat for the text:** only XPert MSE on standard splits was available
(user-provided). If reviewers want full XPert head-to-head we'd need to re-run
XPert; current honest framing = "matches/exceeds on the metric we have, with a
much lighter feature set."

---

## Pillar 2 — Continuous-time trajectory inference (Figure 2)

VeloPert solves one ODE and reads off `x̂(t)` at **any** t; XPert must be
queried at each discrete t independently and has no trajectory consistency.

**Figures:** `benchmarks/figures/trajectory_v3_{0..5}_*.png`
- `trajectory_v3_0_BRD-K64890080.png` — BI-2536 (PLK1 inhibitor), MCF7, dose 10
  → recommended lead figure. gene #124 sigmoidal saturating fit, gene #545
  monotonic decline, gene #651 bell-shaped (early-peak-then-decay).
- `trajectory_v3_1_BRD-K16478699.png` — PLX-4720 (BRAF inhibitor), MDAMB231.

**Caption draft:**
> Figure 2. VeloPert produces smooth, biologically plausible continuous-time
> trajectories. For a held-out (drug, dose, cell-line) trajectory, the ODE
> solution x̂(t) (blue) is shown over t∈[0,24] h with the three measured L1000
> anchors (red). Different genes exhibit qualitatively different learned
> dynamics — sigmoidal saturation (#124), monotonic decline (#545), and
> transient peak-then-decay (#651) — none of which can be obtained from a
> discrete-time model.

**Methods note (the v1→v2→v3 story — strong for a Methods/ablation paragraph):**
All three variants have **identical anchor-point metrics** (MSE ≈ 0.199); they
differ only *between* the measured time points:
- **v1** (decoder = [z_t, x0_proj]): ODE settles to a near-zero velocity field
  because the decoder can satisfy the loss from x0_proj alone → trajectories
  collapse to flat lines.
- **v2** (decoder += multi-frequency sin/cos TimeEncoder, freqs up to 128):
  fits the 3 anchors but the decoder memorizes 3 encoder outputs → wild
  high-frequency oscillation between anchors.
- **v3** (decoder += learnable smooth MLP time encoder, 1→32→16): C⁰-smooth in
  t, no frequency aliasing → smooth trajectories that match the anchors.

This ablation is a clean demonstration that the *form* of the time
representation, not capacity, controls interpolation behavior.

---

## Pillar 3 — Velocity field recovers MoA (Figure 3)

`v₀ = ODEFunc(0, z₀, drug_embed)` — initial latent velocity, a byproduct of
training (no MoA supervision). Per-drug v₀ = mean over that drug's cells.
432 drugs across 27 MoA classes (≥10 drugs/MoA). Source:
`benchmarks/figures/moa_recovery_v3.csv`.

| Representation | dim | kNN-5 MoA acc | KMeans NMI | avg purity |
|---|---|---|---|---|
| Random baseline | — | 0.037 | — | — |
| Morgan FP | 1024 | 0.310 | 0.376 | 0.286 |
| VeloPert v3 drug_embed | 128 | 0.368 | 0.415 | 0.349 |
| **VeloPert v3 v₀** | 256 | **0.364** | 0.421 | 0.344 |
| HG (pre-trained chem.) | 256 | 0.618 | 0.554 | 0.548 |
| HG ⊕ v₀ | 512 | 0.528 | 0.546 | — |

**Figures:**
- `fig_moa_comparison_v3.png` — 3-panel UMAP (Morgan / HG / v₀)
- `fig_moa_zoom_v3.png` — zoom on HDAC/HSP/Topo/PI3K inhibitors
- `fig_moa_purity_v3.png` — per-MoA kNN purity bar chart

**Claims that hold:**
- v₀ recovers MoA **~22% better than Morgan FP** (purity 0.344 vs 0.286),
  ≈10× above random — *without any MoA or chemical-similarity supervision*.
- Largest gains on enzyme-inhibitor families where chemistry is uninformative
  (structurally diverse, functionally conserved): HDAC, HSP, Topoisomerase,
  PI3K inhibitors form tight v₀ clusters that Morgan FP scatters.

**Caption draft:**
> Figure 3. The learned velocity field captures mechanism of action. (a) UMAP
> of per-drug representations colored by MoA. (b) Enzyme-inhibitor families
> that are structurally heterogeneous (scattered under Morgan FP) form coherent
> clusters in v₀ space. (c) Per-MoA neighborhood purity; v₀ exceeds Morgan FP
> on the majority of classes despite no MoA supervision.

**Required honesty (put in Discussion, do NOT hide):**
- The dedicated pre-trained chemical embedding **HG remains stronger** for MoA
  (0.548 vs 0.344). v₀ is *not* a replacement for chemistry-pretrained
  features.
- HG ⊕ v₀ (0.528) is **worse than HG alone** (0.548) → v₀ is **not
  complementary** to HG; do not claim it adds orthogonal information.
- Correct framing: v₀ is an *emergent interpretability property* validating
  that the latent dynamics are biologically grounded — **not** a MoA SOTA tool.

---

## Datasets

| Dataset | cells | drugs | dose | time | use |
|---|---|---|---|---|---|
| L1000-MDMT (subset) | 68,830 | 1,977 | 0.04–160 | 3/6/24 h | main: all 3 pillars |
| L1000-SDST | 78,453 | 8,276 | 10 (const) | 24 h (const) | supplementary (no trajectory; richer MoA stats) |

SDST 5-fold, clean recompute (`SUMMARY_sdst_v3_5fold_clean.md`):

| | MSE | R²_deg | Pearson_deg | R² |
|---|---|---|---|---|
| v1 | 0.2716 | 0.4610 | 0.6609 | 0.9455 |
| v3 | 0.2713 | 0.4615 | 0.6602 | 0.9456 |

Higher MSE than MDMT because 4× more drugs (harder) but stable across folds.
**v3 ≈ v1 on SDST** — expected and useful for the paper: SDST is single-time
(all t=24 h), so the SmoothTimeEncoder input is constant and the v3 decoder
degenerates to v1 behavior. This is a clean control showing the v3 time-encoder
change is **targeted** (benefits multi-time trajectory inference, neutral/no
harm on single-time data).

---

## Architecture (Methods section)

- **Encoder** g(978) → 1024 → LayerNorm → ReLU → 256 latent (z₀)
- **Drug encoder** Morgan FP (1024) → 2× FiLM layers conditioned on
  log1p(dose) → 128-d drug embedding
- **ODEFunc** v(t,z;drug) = max_v·tanh( (MLP_cell([z, t_emb]) ⊙ (1+tanh γ) +
  β) / max_v ), max_v=10; (γ,β)=W_mod·drug_embed; rk4 fixed step 0.1
- **Time, ODE-internal**: TimeEncoder = sin/cos of log1p(t)·{1,2,…,128}·π
- **Time, decoder (v3)**: SmoothTimeEncoder = Linear(1→32)→ReLU→Linear(32→16)
  — the key v3 change
- **Decoder** [z_final(256), x0_proj(64), t_emb(16)] → 1024 → 978
- **Loss** = 1.0·MSE + 1.0·(1−cos(Δ̂,Δ)) + 5.0·MSE_deg + 0.01·‖v₀‖ +
  0.1·curvature; dir term warmup 5 epochs; Adam 1e-4; grad clip 1.0; early
  stop patience 20; epochs ≤ 1000 (converges ~170–230)
- **v₀** = ODEFunc(0, z₀, drug_embed) — interpretability byproduct
- ~3.87M trainable params

---

## Honest limitations (Discussion)

1. **Cold splits**: on cold-drug / cold-dose&time / time-extrapolation splits,
   XPert wins — it leverages pre-trained HG/PPI/atom features VeloPert doesn't
   use. VeloPert reaches ~80–90% of XPert there. Frame as the price of a
   lightweight, pre-training-free model.
2. **v₀ < HG** for MoA, and not complementary to HG (see Pillar 3).
3. **L1000 time resolution**: MDMT has only 3 time points; the 3 measurements
   per (drug,dose,cell) are independent experiments, not a true longitudinal
   series, so trajectory ground truth between anchors is inherently noisy.
   Continuous-time inference is a *modeling capability*, validated at the 3
   anchors; we do not claim sub-3h accuracy.
4. Continuous-trajectory figures are cherry-picked clean (drug,dose,cell-line)
   trajectories — state this explicitly ("representative trajectories where the
   measured anchors follow a smooth shape").

---

## Asset index

**Numbers**
- `benchmarks/logs/SUMMARY_v3_5fold_clean.md` — Table 1 (v3 vs v1, clean)
- `benchmarks/logs/SUMMARY_sdst_5fold.md` — SDST supplementary
- `benchmarks/figures/moa_recovery_v3.csv` — Pillar 3 numbers

**Figures**
- `benchmarks/figures/trajectory_v3_{0..5}_*.png` — Figure 2 candidates
- `benchmarks/figures/fig_moa_comparison_v3.png` — Figure 3a
- `benchmarks/figures/fig_moa_zoom_v3.png` — Figure 3b
- `benchmarks/figures/fig_moa_purity_v3.png` — Figure 3c

**Code**
- `velopert_models/model_v3.py`, `scripts/train_v3.py` — canonical model
- `scripts/reeval_v3_5fold.py` — clean metric recompute (use this, not logs)
- `scripts/make_moa_figure_v3.py` — Figure 3 generator
- `scripts/plot_trajectories_paper.py` — Figure 2 generator
- Backup of original baseline: `/home/zhouzhecheng_cluster/project/VeloPert_backup_2026-05-14.tar.gz`

**Checkpoints**
- `saved_models/velopert_v3_split_{1..5}_best.pth` — v3 5-fold
- `saved_models/mdmt_split/velopert_split_{1..5}_best.pth` — v1 ablation
- `saved_models/sdst_split/` — sdst v1

---

## Suggested paper structure

1. **Intro** — perturbation prediction; time treated as discrete by prior work;
   our continuous latent-ODE.
2. **Methods** — architecture above; include the v1→v2→v3 time-encoder ablation
   as a design-justification subsection.
3. **Results 1 (Table 1)** — standard-split accuracy, lighter feature set.
4. **Results 2 (Fig 2)** — continuous-time trajectory inference (unique).
5. **Results 3 (Fig 3)** — emergent MoA structure in v₀ (interpretability).
6. **Discussion** — limitations 1–4 above; future work (multi-omics, denser
   time sampling, combining with pre-trained chem embeddings).

---

## Open / optional next steps

- [x] v3 on SDST 5-fold — done, v3 ≈ v1 (single-time control, see Datasets)
- [ ] cross-attention ablation (task #27) — expected "limited gain", a clean
      negative ablation for the paper
- [ ] more paper-quality trajectory examples / supplementary gallery
- [ ] full XPert head-to-head on standard splits if reviewers demand it
