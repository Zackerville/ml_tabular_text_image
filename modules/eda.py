"""Exploratory data analysis helpers for tabular, text and image data.

Every plotting function takes ``save_as=`` (file name inside ``results/figures``,
saved at 150 dpi) and returns the matplotlib figure.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

PALETTE = "#4C72B0"


def _save(fig, save_as):
    if save_as:
        path = config.FIG_DIR / save_as
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def _grid(n: int, ncols: int = 3, w: float = 4.2, h: float = 3.0):
    ncols = min(ncols, max(n, 1))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.axis("off")
    return fig, axes


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


# --------------------------------------------------------------------------- #
# Tabular
# --------------------------------------------------------------------------- #
def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Columns with missing values: count, percentage, dtype and cardinality."""
    n_missing = df.isna().sum()
    out = pd.DataFrame({"n_missing": n_missing,
                        "pct_missing": (n_missing / max(len(df), 1) * 100).round(2),
                        "dtype": df.dtypes.astype(str),
                        "n_unique": df.nunique()})
    return out[out["n_missing"] > 0].sort_values("n_missing", ascending=False)


def plot_missing(df: pd.DataFrame, save_as: str | None = None):
    mt = missing_table(df)
    fig, ax = plt.subplots(figsize=(7, max(2.0, 0.45 * len(mt) + 1.2)))
    if mt.empty:
        ax.text(0.5, 0.5, "Không có giá trị thiếu", ha="center", va="center")
        ax.axis("off")
    else:
        mt = mt.iloc[::-1]
        bars = ax.barh(mt.index, mt["pct_missing"], color=PALETTE)
        for b, n, p in zip(bars, mt["n_missing"], mt["pct_missing"]):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {n:,} ({p:.2f}%)",
                    va="center", fontsize=9)
        ax.set_xlim(0, max(mt["pct_missing"].max() * 1.3, 1))
        ax.set_xlabel("% giá trị thiếu")
        ax.set_title("Giá trị thiếu theo cột")
    fig.tight_layout()
    return _save(fig, save_as)


def describe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """``describe()`` plus skewness and the share of IQR outliers per numeric column."""
    num = df[[c for c in df.columns if _is_numeric(df[c])]]
    desc = num.describe().T
    desc["skew"] = num.skew()
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    outlier = ((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).mean() * 100
    desc["pct_outlier_iqr"] = outlier.round(2)
    return desc.round(3)


def plot_numeric_dists(df: pd.DataFrame, cols, hue: str | None = None, bins: int = 40,
                       clip_q: float = 0.99, save_as: str | None = None):
    """Histograms of numeric columns (x-axis clipped at ``clip_q`` to keep the bulk visible)."""
    cols = list(cols)
    fig, axes = _grid(len(cols))
    for ax, c in zip(axes, cols):
        s = df[c].dropna()
        hi = s.quantile(clip_q) if len(s) else 1
        lo = s.min() if len(s) else 0
        edges = np.linspace(lo, hi if hi > lo else lo + 1, bins + 1)
        if hue is None:
            ax.hist(s.clip(upper=hi), bins=edges, color=PALETTE)
        else:
            for val, g in df.groupby(hue):
                ax.hist(g[c].dropna().clip(upper=hi), bins=edges, alpha=0.55, density=True,
                        label=f"{hue}={val}")
            ax.legend(fontsize=7)
        ax.set_title(c, fontsize=10)
    fig.suptitle("Phân phối các biến số" + (f" theo {hue} (mật độ)" if hue else ""), y=1.0)
    fig.tight_layout()
    return _save(fig, save_as)


def plot_boxplots(df: pd.DataFrame, cols, save_as: str | None = None):
    """Box plots (whiskers at 1.5 IQR) to spot outliers."""
    cols = list(cols)
    fig, axes = _grid(len(cols), ncols=4, w=3.2, h=3.0)
    for ax, c in zip(axes, cols):
        ax.boxplot(df[c].dropna().to_numpy(), widths=0.6,
                   flierprops={"markersize": 2, "alpha": 0.4})
        ax.set_title(c, fontsize=10)
        ax.set_xticks([])
    fig.suptitle("Boxplot phát hiện ngoại lai", y=1.0)
    fig.tight_layout()
    return _save(fig, save_as)


def plot_target_by_category(df: pd.DataFrame, col: str, target: str, top: int = 12,
                            save_as: str | None = None, ax=None):
    """Mean of a binary target per category (bar) with the category size (annotation)."""
    s = df[col].astype(object).where(df[col].notna(), "(missing)")
    g = (pd.DataFrame({"cat": s, "t": df[target]}).groupby("cat")["t"]
         .agg(["mean", "size"]).sort_values("size", ascending=False).head(top))
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(max(5, 0.6 * len(g) + 2), 3.6))
    else:
        fig = ax.figure
    bars = ax.bar(g.index.astype(str), g["mean"], color=PALETTE)
    ax.axhline(df[target].mean(), color="crimson", ls="--", lw=1, label="trung bình toàn bộ")
    for b, n in zip(bars, g["size"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{n:,}", ha="center",
                va="bottom", fontsize=7, rotation=90 if len(g) > 8 else 0)
    ax.set_ylim(0, min(1.0, g["mean"].max() * 1.35 + 0.05))
    ax.set_ylabel(f"tỷ lệ {target}=1")
    ax.set_title(f"{col} (số trên cột = số mẫu)", fontsize=10)
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.legend(fontsize=7)
    if own:
        fig.tight_layout()
        return _save(fig, save_as)
    return fig


def plot_target_by_categories(df: pd.DataFrame, cols, target: str, top: int = 12,
                              save_as: str | None = None):
    """Grid version of :func:`plot_target_by_category`."""
    cols = list(cols)
    fig, axes = _grid(len(cols), ncols=3, w=5.0, h=3.6)
    for ax, c in zip(axes, cols):
        plot_target_by_category(df, c, target, top=top, ax=ax)
    fig.tight_layout()
    return _save(fig, save_as)


def plot_corr(df: pd.DataFrame, method: str = "spearman", save_as: str | None = None):
    """Correlation heat-map of the numeric columns."""
    num = df[[c for c in df.columns if _is_numeric(df[c])]]
    corr = num.corr(method=method)
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.5 * n + 3, 0.5 * n + 2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(n), corr.columns, fontsize=8)
    if n <= 22:
        for i in range(n):
            for j in range(n):
                v = corr.iat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if abs(v) > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"Ma trận tương quan ({method})")
    fig.tight_layout()
    return _save(fig, save_as)


def plot_class_balance(y, labels=None, save_as: str | None = None, title: str = "Phân phối nhãn"):
    """Bar chart of the number of samples per class (count and percentage)."""
    counts = pd.Series(np.asarray(y)).value_counts().sort_index()
    names = [labels[int(i)] for i in counts.index] if labels is not None else counts.index.astype(str)
    fig, ax = plt.subplots(figsize=(max(4.5, 0.75 * len(counts) + 2), 3.6))
    bars = ax.bar(names, counts.values, color=PALETTE)
    total = counts.sum()
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n{v / total:.1%}", ha="center",
                va="bottom", fontsize=8)
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_ylabel("số mẫu")
    ax.set_title(title)
    if len(counts) > 4:
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
    fig.tight_layout()
    return _save(fig, save_as)


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #
_WORD = re.compile(r"\S+")


def text_length_stats(texts, labels=None, class_names=None) -> pd.DataFrame:
    """Word/character length statistics, overall and (optionally) per class."""
    s = pd.Series(list(texts))
    lengths = pd.DataFrame({"n_words": s.str.count(r"\S+").to_numpy(),
                            "n_chars": s.str.len().to_numpy()})

    def _row(d):
        w = d["n_words"]
        return {"n_docs": len(d), "words_mean": w.mean(), "words_median": w.median(),
                "words_std": w.std(), "words_min": w.min(), "words_p95": w.quantile(0.95),
                "words_p99": w.quantile(0.99), "words_max": w.max(),
                "chars_mean": d["n_chars"].mean()}

    rows = {"all": _row(lengths)}
    if labels is not None:
        labels = np.asarray(labels)
        for c in np.unique(labels):
            name = class_names[int(c)] if class_names is not None else str(c)
            rows[name] = _row(lengths[labels == c])
    out = pd.DataFrame(rows).T.round(2)
    return out.astype({"n_docs": int})


def plot_length_hist(texts, labels=None, class_names=None, bins: int = 60,
                     save_as: str | None = None):
    """Distribution of document length in words: overall and per class."""
    n_words = pd.Series(list(texts)).str.count(r"\S+").to_numpy()
    hi = np.quantile(n_words, 0.999)
    edges = np.linspace(0, hi, bins + 1)
    ncols = 2 if labels is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 3.8), squeeze=False)
    ax = axes[0, 0]
    ax.hist(np.clip(n_words, 0, hi), bins=edges, color=PALETTE)
    for q, ls in ((0.5, "-"), (0.95, "--"), (0.99, ":")):
        v = np.quantile(n_words, q)
        ax.axvline(v, color="crimson", ls=ls, lw=1, label=f"p{int(q * 100)} = {v:.0f}")
    ax.set_xlabel("số từ / văn bản")
    ax.set_ylabel("số văn bản")
    ax.set_title("Phân phối độ dài văn bản")
    ax.legend(fontsize=8)
    if labels is not None:
        labels = np.asarray(labels)
        ax = axes[0, 1]
        data, names = [], []
        for c in np.unique(labels):
            data.append(n_words[labels == c])
            names.append(class_names[int(c)] if class_names is not None else str(c))
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(names) + 1), names)
        ax.set_ylabel("số từ / văn bản")
        ax.set_title("Độ dài theo lớp (không vẽ ngoại lai)")
    fig.tight_layout()
    return _save(fig, save_as)


def top_ngrams(texts, n: int = 1, k: int = 20, stop_words="english", min_df: int = 1) -> pd.DataFrame:
    """Top-``k`` most frequent word n-grams (after stop-word removal)."""
    from sklearn.feature_extraction.text import CountVectorizer

    vec = CountVectorizer(ngram_range=(n, n), stop_words=stop_words, min_df=min_df,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
    X = vec.fit_transform(texts)
    freq = np.asarray(X.sum(axis=0)).ravel()
    order = np.argsort(-freq)[:k]
    terms = vec.get_feature_names_out()
    return pd.DataFrame({"ngram": terms[order], "count": freq[order]})


def plot_top_ngrams_by_class(texts, labels, class_names, n: int = 1, k: int = 15,
                             save_as: str | None = None):
    """Top n-grams of each class side by side."""
    texts = np.asarray(list(texts), dtype=object)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    fig, axes = _grid(len(classes), ncols=4, w=3.6, h=0.27 * k + 1.2)
    for ax, c in zip(axes, classes):
        t = top_ngrams(texts[labels == c], n=n, k=k).iloc[::-1]
        ax.barh(t["ngram"], t["count"], color=PALETTE)
        ax.set_title(class_names[int(c)], fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", labelsize=7)
    kind = {1: "unigram", 2: "bigram", 3: "trigram"}.get(n, f"{n}-gram")
    fig.suptitle(f"Top {k} {kind} theo lớp (đã bỏ stopwords)", y=1.0)
    fig.tight_layout()
    return _save(fig, save_as)


def vocab_stats(texts, min_counts=(1, 2, 5)) -> pd.DataFrame:
    """Vocabulary size (lower-cased word tokens) at several minimum frequencies."""
    counter: Counter = Counter()
    for t in texts:
        counter.update(re.findall(r"[a-z0-9']+", t.lower()))
    total = sum(counter.values())
    rows = [{"min_count": m, "vocab_size": sum(1 for v in counter.values() if v >= m)}
            for m in min_counts]
    out = pd.DataFrame(rows)
    out["total_tokens"] = total
    return out


def plot_wordcloud(texts, save_as: str | None = None, max_words: int = 150):
    """Optional word cloud; returns ``None`` when the ``wordcloud`` package is absent."""
    try:
        from wordcloud import STOPWORDS, WordCloud
    except Exception:
        print("wordcloud is not installed -> skipped")
        return None
    wc = WordCloud(width=900, height=450, background_color="white", max_words=max_words,
                   stopwords=STOPWORDS, random_state=config.SEED).generate(" ".join(texts))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.imshow(wc)
    ax.axis("off")
    return _save(fig, save_as)


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def image_size_stats(paths, sample: int | None = None) -> pd.DataFrame:
    """Count images by (width, height, mode, format). Only headers are read, so it is fast."""
    from PIL import Image

    paths = list(paths)
    if sample and sample < len(paths):
        rng = np.random.default_rng(config.SEED)
        paths = [paths[i] for i in rng.choice(len(paths), sample, replace=False)]
    counter: Counter = Counter()
    for p in paths:
        with Image.open(p) as im:
            counter[(im.width, im.height, im.mode, len(im.getbands()), im.format)] += 1
    rows = [{"width": w, "height": h, "mode": m, "channels": c, "format": f, "n_images": n}
            for (w, h, m, c, f), n in counter.most_common()]
    return pd.DataFrame(rows)


def plot_sample_grid(index_df: pd.DataFrame, per_class: int = 8, save_as: str | None = None,
                     seed: int = config.SEED):
    """Random sample images: one row per class."""
    from PIL import Image

    classes = sorted(index_df["label"].unique())
    fig, axes = plt.subplots(len(classes), per_class,
                             figsize=(1.15 * per_class + 1.6, 1.15 * len(classes)), squeeze=False)
    for r, c in enumerate(classes):
        sub = index_df[index_df["label"] == c]
        sub = sub.sample(min(per_class, len(sub)), random_state=seed)
        for k in range(per_class):
            ax = axes[r, k]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if k < len(sub):
                with Image.open(sub["path"].iloc[k]) as im:
                    ax.imshow(im.convert("RGB"))
            if k == 0:
                ax.set_ylabel(c, rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle("Ảnh mẫu theo lớp", y=1.0)
    fig.tight_layout(pad=0.3)
    return _save(fig, save_as)


def mean_rgb_by_class(images: np.ndarray, labels, class_names) -> pd.DataFrame:
    """Mean and standard deviation of each RGB channel per class (0..255 scale)."""
    labels = np.asarray(labels)
    rows = []
    for c in np.unique(labels):
        x = images[labels == c].reshape(-1, 3).astype(np.float32)
        m, s = x.mean(axis=0), x.std(axis=0)
        rows.append({"class": class_names[int(c)], "R_mean": m[0], "G_mean": m[1], "B_mean": m[2],
                     "R_std": s[0], "G_std": s[1], "B_std": s[2], "brightness": m.mean()})
    return pd.DataFrame(rows).round(2)


def plot_mean_rgb_by_class(images: np.ndarray, labels, class_names, save_as: str | None = None):
    """Grouped bars of the mean R/G/B value per class + the resulting mean colour swatch."""
    stats = mean_rgb_by_class(images, labels, class_names)
    x = np.arange(len(stats))
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(stats) + 2), 4))
    for k, (ch, col) in enumerate(zip("RGB", ("#d62728", "#2ca02c", "#1f77b4"))):
        ax.bar(x + (k - 1) * 0.26, stats[f"{ch}_mean"], width=0.26, color=col, label=ch)
    for i, row in stats.iterrows():
        colour = np.clip([row["R_mean"], row["G_mean"], row["B_mean"]], 0, 255) / 255
        ax.add_patch(plt.Rectangle((i - 0.39, -14), 0.78, 9, color=colour, clip_on=False))
    ax.set_xticks(x, stats["class"], rotation=45, ha="right")
    ax.tick_params(axis="x", pad=14)
    ax.set_ylabel("giá trị trung bình (0-255)")
    ax.set_title("Màu RGB trung bình theo lớp (ô màu = màu trung bình)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, save_as)


def plot_pixel_intensity_hist(images: np.ndarray, labels=None, class_names=None,
                              save_as: str | None = None, max_images: int = 3000):
    """Pixel-intensity histogram per RGB channel (overall), and brightness per class."""
    rng = np.random.default_rng(config.SEED)
    idx = np.arange(len(images))
    if len(idx) > max_images:
        idx = np.sort(rng.choice(idx, max_images, replace=False))
    sub = images[idx]
    ncols = 2 if labels is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 3.8), squeeze=False)
    ax = axes[0, 0]
    for k, (ch, col) in enumerate(zip("RGB", ("#d62728", "#2ca02c", "#1f77b4"))):
        hist = np.bincount(sub[..., k].ravel(), minlength=256) / sub[..., k].size
        ax.plot(np.arange(256), hist, color=col, label=ch)
    ax.set_xlabel("cường độ điểm ảnh")
    ax.set_ylabel("tỷ lệ")
    ax.set_title(f"Histogram cường độ theo kênh ({len(sub):,} ảnh)")
    ax.legend(fontsize=8)
    if labels is not None:
        labels = np.asarray(labels)[idx]
        ax = axes[0, 1]
        bright = sub.reshape(len(sub), -1).mean(axis=1)
        data, names = [], []
        for c in np.unique(labels):
            data.append(bright[labels == c])
            names.append(class_names[int(c)] if class_names is not None else str(c))
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(names) + 1), names, rotation=45, ha="right")
        ax.set_ylabel("độ sáng trung bình của ảnh")
        ax.set_title("Độ sáng theo lớp")
    fig.tight_layout()
    return _save(fig, save_as)


def plot_embedding_2d(features: np.ndarray, labels, class_names, save_as: str | None = None,
                      max_points: int = 3000, title: str = "t-SNE", seed: int = config.SEED):
    """2-D t-SNE projection (after PCA to 50 dims) of a feature matrix, coloured by class."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(features))
    if len(idx) > max_points:
        idx = np.sort(rng.choice(idx, max_points, replace=False))
    x = np.asarray(features[idx], dtype=np.float32)
    x = PCA(n_components=min(50, x.shape[1], len(x) - 1), random_state=seed).fit_transform(x)
    z = TSNE(n_components=2, init="pca", random_state=seed,
             perplexity=min(30, max(5, len(x) // 20))).fit_transform(x)
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.get_cmap("tab10")
    for c in np.unique(labels[idx]):
        m = labels[idx] == c
        ax.scatter(z[m, 0], z[m, 1], s=6, color=cmap(int(c) % 10), label=class_names[int(c)],
                   alpha=0.75)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    ax.legend(fontsize=8, markerscale=2.5, loc="best")
    fig.tight_layout()
    return _save(fig, save_as)
