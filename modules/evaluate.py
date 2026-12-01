"""Metrics, experiment logging and result plots shared by the three tasks."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import config, utils

METRIC_COLUMNS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_pos", "roc_auc"]
RESULT_COLUMNS = ["task", "experiment", "feature", "model", "params", *METRIC_COLUMNS,
                  "fit_time_s", "predict_time_s", "split"]
KEY_COLUMNS = ["task", "experiment", "feature", "model", "params", "split"]


def evaluate(y_true, y_pred, y_score=None, average: str = "macro") -> dict:
    """Standard metric set used by every experiment.

    ``f1_pos`` (F1 of class 1) is only defined for binary problems. ``roc_auc``
    needs ``y_score``: a 1-D score/probability of the positive class for binary
    problems, or an ``(n, k)`` probability matrix for multi-class (OvR, macro).
    Undefined metrics are returned as NaN.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.unique(np.concatenate([y_true, y_pred]))
    binary = len(np.unique(y_true)) <= 2 and set(labels) <= {0, 1}
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        f"precision_{average}": precision_score(y_true, y_pred, average=average, zero_division=0),
        f"recall_{average}": recall_score(y_true, y_pred, average=average, zero_division=0),
        f"f1_{average}": f1_score(y_true, y_pred, average=average, zero_division=0),
        "f1_pos": f1_score(y_true, y_pred, pos_label=1, zero_division=0) if binary else np.nan,
        "roc_auc": np.nan,
    }
    if y_score is not None:
        y_score = np.asarray(y_score, dtype=float)
        try:
            if binary:
                if y_score.ndim == 2:
                    y_score = y_score[:, 1]
                out["roc_auc"] = roc_auc_score(y_true, y_score)
            elif y_score.ndim == 2 and np.allclose(y_score.sum(axis=1), 1.0, atol=1e-3):
                out["roc_auc"] = roc_auc_score(y_true, y_score, multi_class="ovr", average="macro")
        except ValueError:
            pass
    return {k: float(v) for k, v in out.items()}


def _params_str(params) -> str:
    if params is None:
        return ""
    if isinstance(params, str):
        return params
    return json.dumps(params, sort_keys=True, default=str, ensure_ascii=False)


class ResultsLogger:
    """Collects one row per experiment and writes ``results/<task>_results.csv``.

    Rows are identified by ``(task, experiment, feature, model, params, split)``:
    logging the same key again (re-running a cell, or re-running the notebook
    with ``reset=False``) replaces the old row instead of duplicating it.
    """

    def __init__(self, task: str, reset: bool = False):
        self.task = task
        self.path = config.RESULTS_DIR / f"{task}_results.csv"
        self.rows: list[dict] = []
        if not reset and self.path.exists():
            self.rows = pd.read_csv(self.path, keep_default_na=True).to_dict("records")
            for r in self.rows:
                r["params"] = "" if pd.isna(r.get("params")) else r["params"]

    def log(self, experiment: str, feature: str, model: str, params=None, metrics: dict | None = None,
            fit_time: float = np.nan, predict_time: float = np.nan, split: str = "val",
            **extra) -> dict:
        row = {"task": self.task, "experiment": experiment, "feature": feature, "model": model,
               "params": _params_str(params)}
        metrics = metrics or {}
        for m in METRIC_COLUMNS:
            row[m] = metrics.get(m, np.nan)
        row.update({"fit_time_s": fit_time, "predict_time_s": predict_time, "split": split})
        row.update({k: v for k, v in metrics.items() if k not in row})   # e.g. *_std columns
        row.update(extra)
        key = tuple(row[k] for k in KEY_COLUMNS)
        self.rows = [r for r in self.rows if tuple(r.get(k) for k in KEY_COLUMNS) != key]
        self.rows.append(row)
        return row

    def to_frame(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame(columns=RESULT_COLUMNS)
        df = pd.DataFrame(self.rows)
        extra = [c for c in df.columns if c not in RESULT_COLUMNS]
        return df[RESULT_COLUMNS + extra].reset_index(drop=True)

    def save(self, verbose: bool = True):
        df = self.to_frame()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.path, index=False)
        if verbose:
            print(f"saved {utils.rel(self.path)} ({len(df)} rows)")
        return self.path

    def view(self, experiment: str | None = None, split: str | None = None,
             sort_by: str | None = None, cols: list[str] | None = None) -> pd.DataFrame:
        """Convenience filter for displaying part of the results in a notebook."""
        df = self.to_frame()
        if experiment is not None:
            exps = [experiment] if isinstance(experiment, str) else list(experiment)
            df = df[df["experiment"].isin(exps)]
        if split is not None:
            df = df[df["split"] == split]
        if sort_by is not None and len(df):
            df = df.sort_values(sort_by, ascending=False)
        df = df.dropna(axis=1, how="all")
        if cols:
            df = df[[c for c in cols if c in df.columns]]
        return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Plots / reports
# --------------------------------------------------------------------------- #
def _save(fig, save_as):
    if save_as:
        path = config.FIG_DIR / save_as
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion(y_true, y_pred, labels, save_as: str | None = None, title: str | None = None):
    """Confusion matrix as counts (left) and row-normalised recall (right)."""
    labels = list(labels)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(labels)
    size = max(4.2, 0.62 * n + 2.4)
    fig, axes = plt.subplots(1, 2, figsize=(2 * size + 1, size))
    for ax, mat, fmt, sub in ((axes[0], cm, "d", "Số mẫu"),
                              (axes[1], cm_norm, ".2f", "Chuẩn hoá theo hàng (recall)")):
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=None if fmt == "d" else 1)
        thresh = mat.max() / 2 if mat.size else 0
        for i in range(n):
            for j in range(n):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                        fontsize=8 if n > 6 else 10,
                        color="white" if mat[i, j] > thresh else "black")
        ax.set_xticks(range(n), labels, rotation=45, ha="right")
        ax.set_yticks(range(n), labels)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
        ax.set_title(sub)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, save_as)


def save_classification_report(y_true, y_pred, labels, name: str, verbose: bool = True) -> dict:
    """Write ``results/<name>.txt`` and ``.json`` with the per-class report."""
    labels = list(labels)
    ids = list(range(len(labels)))
    txt = classification_report(y_true, y_pred, labels=ids, target_names=labels, digits=4,
                                zero_division=0)
    rep = classification_report(y_true, y_pred, labels=ids, target_names=labels, digits=4,
                                zero_division=0, output_dict=True)
    base = config.RESULTS_DIR / name
    base.parent.mkdir(parents=True, exist_ok=True)
    base.with_suffix(".txt").write_text(txt, encoding="utf-8")
    base.with_suffix(".json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if verbose:
        print(txt)
        print(f"saved {utils.rel(base.with_suffix('.txt'))} (+ .json)")
    return rep


def plot_roc(y_true, scores: dict, save_as: str | None = None, title: str = "ROC"):
    """ROC curves for a binary problem. ``scores`` maps model name -> positive-class score."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, s):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _save(fig, save_as)


def compare_bar(df: pd.DataFrame, metric: str = "f1_macro", by="model", save_as: str | None = None,
                title: str | None = None, err: str | None = None, top: int | None = None,
                zoom: bool = True):
    """Horizontal bar chart comparing configurations on one metric.

    ``by`` is a column name or a list of columns joined into the bar label.
    ``err`` optionally names a column with the standard deviation (CV runs).
    """
    df = df.copy()
    cols = [by] if isinstance(by, str) else list(by)
    df["_label"] = df[cols].astype(str).agg(" | ".join, axis=1)
    df = df.dropna(subset=[metric]).sort_values(metric, ascending=True)
    if top:
        df = df.tail(top)
    fig, ax = plt.subplots(figsize=(8, max(2.2, 0.36 * len(df) + 1.2)))
    xerr = df[err].to_numpy() if err and err in df.columns else None
    bars = ax.barh(df["_label"], df[metric], xerr=xerr, color="#4C72B0", capsize=2)
    for b, v in zip(bars, df[metric]):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v:.4f}", va="center", fontsize=8)
    if zoom and len(df):
        lo, hi = df[metric].min(), df[metric].max()
        pad = max((hi - lo) * 0.35, 0.01)
        ax.set_xlim(max(0, lo - pad), min(1.0, hi + pad) if hi <= 1 else hi + pad)
    ax.set_xlabel(metric)
    ax.set_title(title or f"So sánh cấu hình theo {metric}")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return _save(fig, save_as)


def plot_history(history, x: str = "epoch", panels: dict | None = None,
                 save_as: str | None = None, title: str | None = None):
    """Training curves. ``panels`` maps panel title -> list of columns to draw."""
    h = pd.DataFrame(history)
    panels = panels or {"Loss": [c for c in h.columns if "loss" in c],
                        "Metric": [c for c in h.columns if "f1" in c or "acc" in c]}
    panels = {k: [c for c in v if c in h.columns] for k, v in panels.items()}
    panels = {k: v for k, v in panels.items() if v}
    fig, axes = plt.subplots(1, max(len(panels), 1), figsize=(5.2 * max(len(panels), 1), 3.8),
                             squeeze=False)
    for ax, (name, cols) in zip(axes[0], panels.items()):
        for c in cols:
            s = h[[x, c]].dropna()
            ax.plot(s[x], s[c], marker="o" if len(s) < 30 else None, ms=3, label=c)
        ax.set_xlabel(x)
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, save_as)
