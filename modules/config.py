"""Global configuration: seed, QUICK_RUN flag, project paths and public data URLs.

Other modules must read paths as attributes (``config.FEATURES_DIR``), never
``from modules.config import FEATURES_DIR``, so that :func:`set_quick` can
redirect the output folders at runtime.
"""
from __future__ import annotations

import os
from pathlib import Path

SEED = 42
QUICK_RUN = os.environ.get("QUICK_RUN", "0") == "1"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FEATURES_DIR = ROOT / "features"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
SPLITS_DIR = RESULTS_DIR / "splits"
CACHE_DIR = RESULTS_DIR / "cache"      # checkpoints, never committed

# Number of parallel workers for scikit-learn (Colab free tier has 2 vCPUs).
N_JOBS = int(os.environ.get("N_JOBS", os.cpu_count() or 2))

# Public data sources (no login required).
URLS = {
    "hotel": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv",
    "ag_news_train": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
    "ag_news_test": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
    "glove100": "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz",
    "eurosat": "https://huggingface.co/datasets/torchgeo/eurosat/resolve/c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip",
    "eurosat_fallback": "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
}
MD5 = {
    "eurosat": "c8fa014336c82ac7804f0398fcb19387",
}

AG_NEWS_CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
EUROSAT_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]


def _make_dirs() -> None:
    for d in (DATA_DIR, FEATURES_DIR, RESULTS_DIR, FIG_DIR, SPLITS_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_quick(flag: bool) -> bool:
    """Switch QUICK_RUN on/off.

    In quick mode every output (features, results, figures, splits) goes to a
    ``quick/`` sub-folder so that a smoke run can never overwrite or be mistaken
    for the artefacts of a full run.
    """
    global QUICK_RUN, FEATURES_DIR, RESULTS_DIR, FIG_DIR, SPLITS_DIR, CACHE_DIR
    QUICK_RUN = bool(flag)
    sub = "quick" if QUICK_RUN else ""
    FEATURES_DIR = ROOT / "features" / sub
    RESULTS_DIR = ROOT / "results" / sub
    FIG_DIR = RESULTS_DIR / "figures"
    SPLITS_DIR = RESULTS_DIR / "splits"
    CACHE_DIR = ROOT / "results" / "cache" / sub
    _make_dirs()
    return QUICK_RUN


def get_device() -> str:
    """Return ``"cuda"`` when a GPU is usable, otherwise ``"cpu"``."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # torch missing or broken -> CPU-only code paths
        return "cpu"


set_quick(QUICK_RUN)
