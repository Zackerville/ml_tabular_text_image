"""Small shared utilities: seeding, timing, feature I/O, environment info."""
from __future__ import annotations

import importlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from . import config


def rel(path) -> str:
    """Path relative to the repo root (POSIX style) for log messages; unchanged if outside it."""
    path = Path(path)
    try:
        return path.relative_to(config.ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def set_seed(seed: int = config.SEED) -> int:
    """Seed python, numpy and (if installed) torch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    return seed


class timer:
    """Context manager measuring wall-clock seconds.

    >>> with timer() as t:
    ...     pass
    >>> t.seconds >= 0
    True
    """

    def __init__(self, label: str | None = None, verbose: bool = False):
        self.label, self.verbose, self.seconds = label, verbose, 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0
        if self.verbose:
            print(f"[{self.label or 'timer'}] {self.seconds:.1f}s")
        return False

    def __float__(self):
        return float(self.seconds)


def quiet_warnings() -> None:
    """Silence convergence/future warnings (also in joblib worker processes)."""
    from sklearn.exceptions import ConvergenceWarning

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    os.environ["PYTHONWARNINGS"] = "ignore"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # must be set before transformers / huggingface_hub are imported
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def ensure_packages(packages: dict[str, str]) -> None:
    """``pip install -q`` a package only when its import fails.

    ``packages`` maps import name -> pip name, e.g. ``{"skimage": "scikit-image"}``.
    Versions are deliberately not pinned (pinning can break Colab's torch/CUDA).
    """
    for import_name, pip_name in packages.items():
        try:
            importlib.import_module(import_name)
        except Exception:
            print(f"Installing missing package: {pip_name}")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)
            importlib.invalidate_caches()


# --------------------------------------------------------------------------- #
# Feature files (.npy)
# --------------------------------------------------------------------------- #
def feature_path(name: str) -> Path:
    name = name[:-4] if name.endswith(".npy") else name
    return config.FEATURES_DIR / f"{name}.npy"


def save_npy(arr, name: str, dtype: str | None = "float16", verbose: bool = True) -> Path:
    """Save ``arr`` to ``features/<name>.npy``.

    Float features default to float16 (half the size of float32). If a value
    would overflow float16 the array is stored as float32 instead. Pass
    ``dtype=None`` to keep the array's own dtype (e.g. integer labels).
    """
    arr = np.asarray(arr)
    if dtype is not None:
        if np.dtype(dtype) == np.float16 and arr.size:
            finite = arr[np.isfinite(arr)]
            if finite.size and np.abs(finite).max() > np.finfo(np.float16).max:
                warnings.warn(f"{name}: values overflow float16, saving as float32")
                dtype = "float32"
        arr = arr.astype(dtype)
    path = feature_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    if verbose:
        mb = path.stat().st_size / 1e6
        print(f"saved {rel(path):<48} shape={arr.shape} dtype={arr.dtype} {mb:,.1f} MB")
    return path


def load_npy(name: str, dtype: str | None = "float32") -> np.ndarray:
    """Load ``features/<name>.npy``; float16 files are upcast to ``dtype``."""
    arr = np.load(feature_path(name))
    if dtype is not None and arr.dtype == np.float16:
        arr = arr.astype(dtype)
    return arr


def list_features(prefix: str = ""):
    """DataFrame listing the saved feature files (name, shape, dtype, size)."""
    import pandas as pd

    rows = []
    for p in sorted(config.FEATURES_DIR.glob(f"{prefix}*.np[yz]")):
        if p.suffix == ".npy":
            a = np.load(p, mmap_mode="r")
            shape, dtype = a.shape, str(a.dtype)
        else:
            shape, dtype = "sparse", "float32"
        rows.append({"file": p.name, "shape": shape, "dtype": dtype,
                     "size_MB": round(p.stat().st_size / 1e6, 2)})
    return pd.DataFrame(rows, columns=["file", "shape", "dtype", "size_MB"])


# --------------------------------------------------------------------------- #
# Feature caching (shared by the text and image tasks)
# --------------------------------------------------------------------------- #
def extract_and_cache(name: str, fn, *args, expected_rows: int | None = None,
                      dtype: str = "float16", force: bool = False, **kwargs) -> np.ndarray:
    """Return ``features/<name>.npy`` if it exists (and has ``expected_rows`` rows),
    otherwise compute ``fn(*args, **kwargs)``, save it and return it as float32."""
    path = feature_path(name)
    if path.exists() and not force:
        arr = load_npy(name)
        if expected_rows is None or arr.shape[0] == expected_rows:
            print(f"cache hit {path.name} shape={arr.shape}")
            return arr
        print(f"cache {path.name} has {arr.shape[0]} rows, expected {expected_rows} -> recompute")
    arr = np.asarray(fn(*args, **kwargs))
    save_npy(arr, name, dtype=dtype)
    return arr.astype(np.float32) if np.issubdtype(arr.dtype, np.floating) else arr


def save_splits(arr: np.ndarray, name: str, split_index: dict, dtype: str | None = "float16") -> None:
    """Save the rows of ``arr`` belonging to each split as ``features/<name>_<split>.npy``."""
    for split, idx in split_index.items():
        save_npy(arr[idx], f"{name}_{split}", dtype=dtype)


def load_splits(name: str, splits=("train", "val", "test"), expected: dict | None = None):
    """Load ``features/<name>_<split>.npy`` for every split, or ``None`` if any is missing /
    has an unexpected number of rows."""
    out = {}
    for split in splits:
        path = feature_path(f"{name}_{split}")
        if not path.exists():
            return None
        arr = load_npy(f"{name}_{split}")
        if expected is not None and arr.shape[0] != expected[split]:
            return None
        out[split] = arr
    return out


# --------------------------------------------------------------------------- #
# JSON / environment
# --------------------------------------------------------------------------- #
def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def save_json(obj, path, verbose: bool = True) -> Path:
    """Save ``obj`` as UTF-8 JSON. Relative paths are resolved in ``results/``."""
    path = Path(path)
    if not path.is_absolute():
        path = config.RESULTS_DIR / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_jsonable)
    if verbose:
        print(f"saved {rel(path)}")
    return path


def load_json(path):
    path = Path(path)
    if not path.is_absolute():
        path = config.RESULTS_DIR / path
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def env_info(verbose: bool = True) -> dict:
    """Collect (and print) python / library versions and the GPU in use."""
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "quick_run": config.QUICK_RUN}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "torch", "torchvision",
                "transformers", "timm", "skimage"):
        try:
            info[mod] = importlib.import_module(mod).__version__
        except Exception:
            info[mod] = None
    info["device"] = config.get_device()
    info["gpu"] = None
    if info["device"] == "cuda":
        import torch

        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_GB"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    if verbose:
        for k, v in info.items():
            print(f"{k:>14}: {v}")
    return info
