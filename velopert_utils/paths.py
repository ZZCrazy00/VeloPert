"""Project paths used by command-line entry points."""
from __future__ import annotations

import os
from pathlib import Path

# Repo layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Organized checkpoint subdirectories. Historical projects often wrote all
# checkpoints directly under saved_models/; these folders are now preferred.
CHECKPOINT_DIRS = [
    SAVED_MODELS_DIR,
    SAVED_MODELS_DIR / "standard",
    SAVED_MODELS_DIR / "fewshot",
    SAVED_MODELS_DIR / "ablation",
    SAVED_MODELS_DIR / "ode_reg_grid",
    SAVED_MODELS_DIR / "hparam_search",
    SAVED_MODELS_DIR / "pretrain",
    SAVED_MODELS_DIR / "baselines" / "xpert_mdmt",
    SAVED_MODELS_DIR / "xpert_mdmt",
    SAVED_MODELS_DIR / "mdmt_split",
    SAVED_MODELS_DIR / "sdst_split",
]

# Optional XPert checkout used only by legacy baseline scripts kept locally.
XPERT_ROOT = Path(os.environ.get("XPERT_ROOT", PROJECT_ROOT / "external_baselines" / "XPert-main"))

# Default local datasets. CLI arguments or environment variables may override them.
DEFAULT_DATA_PATH = Path(
    os.environ.get("VELOP_DATA_PATH", PROJECT_ROOT / "data" / "l1000_mdmt_68830_subset.h5ad")
)
DEFAULT_DRUG_FEAT_PATH = Path(
    os.environ.get("VELOP_DRUG_FEAT_PATH", PROJECT_ROOT / "data" / "all_drugs_idx2morgan.npy")
)

# Pre-trained features used by XPert — we now ingest them into VeloPert too for
# a fair architectural comparison.
DEFAULT_HG_DRUG_EMBED_PATH = XPERT_ROOT / "HG_data" / "saved_embedding" / "HG_drug_embeddings.npy"
DEFAULT_PPI_GENE_VECTOR_PATH = XPERT_ROOT / "processed_data" / "PPI_gene_vector_128d.npy"


def ensure_xpert_on_syspath() -> None:
    """Add an optional XPert checkout to sys.path for legacy baseline scripts."""
    import sys

    if not XPERT_ROOT.exists():
        raise FileNotFoundError(
            f"XPert checkout not found at {XPERT_ROOT}. Set XPERT_ROOT to run XPert baselines."
        )
    p = str(XPERT_ROOT.resolve())
    if p not in sys.path:
        sys.path.append(p)


def ensure_project_on_syspath() -> None:
    """Add the VeloPert project root to sys.path."""
    import sys
    p = str(PROJECT_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)


def checkpoint_subdir(split: str, tag: str = "") -> Path:
    """Return the preferred checkpoint folder for a split/tag pair."""
    tag = tag or ""
    if "pretrain" in tag or split.startswith("pretrain"):
        return SAVED_MODELS_DIR / "pretrain"
    if "hparam" in tag:
        return SAVED_MODELS_DIR / "hparam_search"
    if "ode_reg" in tag:
        return SAVED_MODELS_DIR / "ode_reg_grid"
    if "ablate" in tag:
        return SAVED_MODELS_DIR / "ablation"
    if "few_" in split or "_few_" in split or tag.startswith("few"):
        return SAVED_MODELS_DIR / "fewshot"
    if split.startswith("split_") or split in {
        "dose_extrap",
        "time_extrap_clean",
        "time_prognostic",
        "time_diagnostic",
    }:
        return SAVED_MODELS_DIR / "standard"
    return SAVED_MODELS_DIR / "other"


def build_checkpoint_path(split: str, tag: str = "") -> Path:
    """Build the organized checkpoint path used by training."""
    suffix = f"_{tag}" if tag else ""
    return checkpoint_subdir(split, tag) / f"velopert_{split}{suffix}_best.pth"


def resolve_checkpoint_path(path: str | Path) -> Path:
    """Resolve a checkpoint path after artifact cleanup.

    Accepts absolute paths, existing relative paths, or a historical path such
    as saved_models/velopert_split_1_best.pth. If the exact path no longer
    exists, it searches the organized checkpoint folders by basename.
    """
    p = Path(path).expanduser()
    if p.is_absolute() and p.exists():
        return p
    if not p.is_absolute():
        direct = PROJECT_ROOT / p
        if direct.exists():
            return direct
        for root in CHECKPOINT_DIRS:
            candidate = root / p.name
            if candidate.exists():
                return candidate
    if p.exists():
        return p
    raise FileNotFoundError(f"Checkpoint not found: {path}")
