"""Dataset download / loading helpers and reproducible stratified splits.

Every dataset comes from a public URL listed in :mod:`modules.config` and is
stored under ``data/`` (git-ignored). Nothing here needs a login or a mounted
drive.
"""
from __future__ import annotations

import gzip
import hashlib
import shutil
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, utils


# --------------------------------------------------------------------------- #
# Download / extract
# --------------------------------------------------------------------------- #
def md5sum(path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest, md5: str | None = None, retries: int = 3) -> Path:
    """Download ``url`` to ``dest`` with a progress bar.

    Skips the download when ``dest`` already exists (and matches ``md5`` if
    given). Writes to a ``.part`` file first so an interrupted download is never
    mistaken for a complete one.
    """
    import requests
    from tqdm.auto import tqdm

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if md5 is None or md5sum(dest) == md5:
            print(f"[data] found {dest.name} ({dest.stat().st_size / 1e6:.1f} MB), skip download")
            return dest
        print(f"[data] {dest.name}: md5 mismatch, downloading again")
        dest.unlink()

    part = dest.with_name(dest.name + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=60,
                              headers={"User-Agent": "python-requests"}) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0)) or None
                with open(part, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                                 desc=dest.name, leave=False) as bar:
                    for block in r.iter_content(chunk_size=1 << 20):
                        f.write(block)
                        bar.update(len(block))
            if md5 is not None and md5sum(part) != md5:
                raise IOError(f"md5 mismatch for {dest.name}")
            part.replace(dest)
            print(f"[data] downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB) from {url}")
            return dest
        except Exception as err:  # network hiccup -> retry with back-off
            last_err = err
            print(f"[data] attempt {attempt}/{retries} failed for {dest.name}: {err}")
            if part.exists():
                part.unlink()
            time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download {url}") from last_err


def extract(archive, dest) -> Path:
    """Extract a ``.zip``, ``.tar(.gz)`` or single-file ``.gz`` archive into ``dest``."""
    archive, dest = Path(archive), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    elif name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            t.extractall(dest)
    elif name.endswith(".gz"):
        with gzip.open(archive, "rb") as src, open(dest / archive.stem, "wb") as out:
            shutil.copyfileobj(src, out)
    else:
        raise ValueError(f"Unsupported archive type: {archive.name}")
    return dest


# --------------------------------------------------------------------------- #
# Task 1 - Hotel Booking Demand
# --------------------------------------------------------------------------- #
def load_hotel() -> pd.DataFrame:
    """Raw Hotel Booking Demand table (119,390 rows x 32 columns)."""
    path = download(config.URLS["hotel"], config.DATA_DIR / "hotels.csv")
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# Task 2 - AG News
# --------------------------------------------------------------------------- #
def _read_ag_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["label", "title", "description"])
    df["label"] = df["label"].astype(int) - 1          # 1..4 -> 0..3
    df["title"] = df["title"].fillna("").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    df["text"] = df["title"] + ". " + df["description"]
    return df


def load_ag_news() -> tuple[pd.DataFrame, pd.DataFrame]:
    """AG News ``(train_df, test_df)`` with columns label (0..3), title, description, text."""
    d = config.DATA_DIR / "ag_news"
    train = download(config.URLS["ag_news_train"], d / "train.csv")
    test = download(config.URLS["ag_news_test"], d / "test.csv")
    return _read_ag_csv(train), _read_ag_csv(test)


def download_glove() -> Path:
    """GloVe 100d (wiki-gigaword, 400k words) as a gzip text file in word2vec format."""
    return download(config.URLS["glove100"], config.DATA_DIR / "glove" / "glove-wiki-gigaword-100.gz")


# --------------------------------------------------------------------------- #
# Task 3 - EuroSAT RGB
# --------------------------------------------------------------------------- #
def _find_class_root(base: Path) -> Path | None:
    """Locate the folder that directly contains the 10 class folders."""
    if not base.exists():
        return None
    if (base / "AnnualCrop").is_dir():
        return base
    for p in sorted(base.rglob("AnnualCrop")):
        if p.is_dir():
            return p.parent
    return None


def prepare_eurosat() -> Path:
    """Download + unzip EuroSAT RGB and return the folder holding the class folders.

    Tries the HuggingFace mirror used by torchvision first, then Zenodo. The
    class folder is discovered (not hard-coded) because the two archives use
    different top-level names.
    """
    base = config.DATA_DIR / "eurosat"
    root = _find_class_root(base)
    if root is not None:
        print(f"[data] EuroSAT ready at {utils.rel(root)}")
        return root
    sources = [("eurosat", "EuroSAT.zip"), ("eurosat_fallback", "EuroSAT_RGB.zip")]
    last_err: Exception | None = None
    for key, fname in sources:
        try:
            archive = download(config.URLS[key], base / fname, md5=config.MD5.get(key))
            extract(archive, base)
            root = _find_class_root(base)
            if root is not None:
                print(f"[data] EuroSAT ready at {utils.rel(root)}")
                return root
            raise FileNotFoundError("class folders not found after extraction")
        except Exception as err:
            last_err = err
            print(f"[data] source '{key}' failed: {err}")
    raise RuntimeError("EuroSAT could not be prepared from any source") from last_err


def eurosat_index(root=None) -> pd.DataFrame:
    """Index of all EuroSAT images: columns ``path, label, label_id`` (sorted, deterministic)."""
    root = Path(root) if root is not None else prepare_eurosat()
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    rows = []
    for label_id, label in enumerate(classes):
        files = sorted(f for f in (root / label).iterdir()
                       if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        rows.extend((f.as_posix(), label, label_id) for f in files)
    return pd.DataFrame(rows, columns=["path", "label", "label_id"])


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def stratified_split(y, test_size: float | None = 0.2, val_size: float | None = None,
                     seed: int = config.SEED, name: str | None = None) -> dict:
    """Stratified split returning positional indices ``{"train", "val", "test"}``.

    ``test_size`` is a fraction of all rows (``None``/0 -> no test part);
    ``val_size`` is a fraction of the remaining train rows. When ``name`` is
    given the indices are written to ``results/splits/<name>.json`` so the exact
    split can be reproduced and audited.
    """
    from sklearn.model_selection import train_test_split

    y = np.asarray(y)
    idx = np.arange(len(y))
    if test_size:
        train_idx, test_idx = train_test_split(idx, test_size=test_size, stratify=y,
                                               random_state=seed)
    else:
        train_idx, test_idx = idx, np.array([], dtype=int)
    if val_size:
        train_idx, val_idx = train_test_split(train_idx, test_size=val_size,
                                              stratify=y[train_idx], random_state=seed)
    else:
        val_idx = np.array([], dtype=int)
    split = {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}
    assert not (set(split["train"]) & set(split["test"])), "train/test overlap"
    assert not (set(split["train"]) & set(split["val"])), "train/val overlap"
    if name:
        payload = {"seed": seed, "test_size": test_size, "val_size": val_size, "n": int(len(y)),
                   "sizes": {k: int(len(v)) for k, v in split.items()},
                   **{k: v.tolist() for k, v in split.items()}}
        path = config.SPLITS_DIR / f"{name}.json"
        utils.save_json(payload, path, verbose=False)
        print(f"[split] {name}: " + ", ".join(f"{k}={len(v):,}" for k, v in split.items())
              + f" -> {utils.rel(path)}")
    return split


def stratified_subsample(y, n: int, seed: int = config.SEED) -> np.ndarray:
    """Positional indices of a stratified random subsample of size ``n`` (sorted)."""
    from sklearn.model_selection import train_test_split

    y = np.asarray(y)
    if n >= len(y):
        return np.arange(len(y))
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return np.sort(idx)
