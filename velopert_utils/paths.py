"""Centralized default paths for the VeloPert project.

All hardcoded paths previously scattered across scripts live here.
CLI arguments still override these defaults when provided.
"""
from pathlib import Path

# Repo layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
LOGS_DIR = PROJECT_ROOT / "logs"
BENCHMARK_DIR = PROJECT_ROOT / "benchmarks"
BENCHMARK_LOGS_DIR = BENCHMARK_DIR / "logs"
BENCHMARK_SAVED_MODELS_DIR = BENCHMARK_DIR / "saved_models"

# External dependency: XPert-main (for metrics.get_metrics_new, MyDataset, XPertNet)
XPERT_ROOT = Path("/home/zhouzhecheng_cluster/project/XPert-main")
XPERT_TEST_ROOT = Path("/home/zhouzhecheng_cluster/project/test_project/XPert-main")

# Default datasets (L1000 MDMT processed by XPert)
DEFAULT_DATA_PATH = XPERT_TEST_ROOT / "processed_data" / "l1000_mdmt_68830_subset.h5ad"
DEFAULT_DRUG_FEAT_PATH = XPERT_TEST_ROOT / "processed_data" / "all_drugs_idx2morgan.npy"

# Pre-trained features used by XPert — we now ingest them into VeloPert too for
# a fair architectural comparison.
DEFAULT_HG_DRUG_EMBED_PATH = XPERT_ROOT / "HG_data" / "saved_embedding" / "HG_drug_embeddings.npy"
DEFAULT_PPI_GENE_VECTOR_PATH = XPERT_ROOT / "processed_data" / "PPI_gene_vector_128d.npy"


def ensure_xpert_on_syspath() -> None:
    """Add XPert-main to sys.path so `metrics`, `models`, `datasets`, `utils` import."""
    import sys
    p = str(XPERT_ROOT)
    if p not in sys.path:
        sys.path.append(p)


def ensure_project_on_syspath() -> None:
    """Add the VeloPert project root to sys.path."""
    import sys
    p = str(PROJECT_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)
