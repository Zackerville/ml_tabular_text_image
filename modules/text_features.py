"""Task 2 - text cleaning and feature extraction for AG News.

Two families of features:
* traditional sparse features: Bag-of-Words / TF-IDF with word n-grams and an
  optional character n-gram branch;
* deep-learning embeddings: averaged GloVe vectors and pooled hidden states of
  pretrained Transformers. Dense features are cached as ``.npy`` in ``features/``.
"""
from __future__ import annotations

import gzip
import html
import re

import numpy as np

from . import config, utils
from .utils import extract_and_cache, load_splits, save_splits  # noqa: F401  (re-exported)

# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
_RE_APOS = re.compile(r"\s?&?#39;")                       # "Fed #39;s" -> "Fed's"
_RE_NUM_ENTITY = re.compile(r"&?#(\d{2,5});")              # "#36;" -> "$"
_RE_QUOT = re.compile(r"(?:&|\b)quot;")                    # "quot;" -> '"'
_RE_AMP = re.compile(r"(?:&|\b)amp;")                      # "amp;"  -> "&"
_RE_LTGT = re.compile(r"(?:&|\b)(lt|gt);")                 # "lt;b gt;" -> "<b>"
_RE_TAG = re.compile(r"</?[A-Za-z][^<>]{0,300}>")
_RE_URL = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_RE_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_RE_SPACE = re.compile(r"\s+")
_RE_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)?|[^\w\s]")
_STOPWORDS: frozenset | None = None


def _stopwords() -> frozenset:
    global _STOPWORDS
    if _STOPWORDS is None:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        _STOPWORDS = frozenset(ENGLISH_STOP_WORDS)
    return _STOPWORDS


def _chr(match) -> str:
    code = int(match.group(1))
    try:
        return chr(code) if 32 <= code < 0x110000 else " "
    except ValueError:
        return " "


def clean_text(s: str, lowercase: bool = True, remove_stopwords: bool = False,
               strip_numbers: bool = False, url_token: str = "URL") -> str:
    """Repair the artefacts of the AG News dump, then apply the optional normalisations.

    Always applied: broken HTML entities (``#39;`` -> ``'``, ``quot;`` -> ``"``,
    ``&lt;b&gt;`` ...), HTML tags removed, backslash-as-newline -> space, URLs ->
    ``url_token`` and whitespace collapsed.
    Optional: ``lowercase``, ``remove_stopwords`` (scikit-learn English list) and
    ``strip_numbers``.
    """
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    s = s.replace("\\", " ")
    s = _RE_APOS.sub("'", s)
    s = _RE_NUM_ENTITY.sub(_chr, s)
    s = _RE_QUOT.sub('"', s)
    s = _RE_LTGT.sub(lambda m: "<" if m.group(1) == "lt" else ">", s)
    s = _RE_AMP.sub("&", s)
    s = html.unescape(s)
    s = _RE_TAG.sub(" ", s)
    s = _RE_URL.sub(f" {url_token} " if url_token else " ", s)
    if strip_numbers:
        s = _RE_NUMBER.sub(" ", s)
    if lowercase:
        s = s.lower()
    if remove_stopwords:
        stop = _stopwords()
        s = " ".join(t for t in _RE_TOKEN.findall(s) if t.lower() not in stop)
    return _RE_SPACE.sub(" ", s).strip()


def clean_texts(texts, **kwargs) -> list[str]:
    """Vectorised convenience wrapper around :func:`clean_text`."""
    return [clean_text(t, **kwargs) for t in texts]


def artefact_counts(texts) -> dict:
    """How many raw documents contain each kind of artefact (for the EDA section)."""
    import pandas as pd

    s = pd.Series(list(texts))
    patterns = {"#39; (apostrophe)": r"#39;", "quot;": r"quot;", "&lt; / &gt; (HTML tag)": r"&lt;|&gt;",
                "backslash": r"\\", "URL": r"https?://|www\.", "other #NN; entity": r"#(?!39;)\d{2,5};"}
    return {name: int(s.str.contains(pat, regex=True).sum()) for name, pat in patterns.items()}


# --------------------------------------------------------------------------- #
# Sparse (traditional) features
# --------------------------------------------------------------------------- #
DEFAULT_SPARSE_CFG = {
    "vectorizer": "tfidf",        # bow | tfidf
    "lowercase": True,
    "remove_stopwords": False,
    "strip_numbers": False,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 1.0,
    "max_features": None,
    "sublinear_tf": True,
    "char_ngrams": None,          # e.g. (2, 5) adds a char_wb TF-IDF branch (FeatureUnion)
    "char_min_df": 5,
    "char_max_features": None,
}


def describe_sparse_cfg(cfg: dict) -> str:
    cfg = {**DEFAULT_SPARSE_CFG, **cfg}
    lo, hi = cfg["ngram_range"]
    s = f"{cfg['vectorizer']}_w{lo}-{hi}"
    if cfg["char_ngrams"]:
        s += f"+c{cfg['char_ngrams'][0]}-{cfg['char_ngrams'][1]}"
    if cfg["max_features"]:
        s += f"_max{cfg['max_features'] // 1000}k"
    if cfg["remove_stopwords"]:
        s += "_nostop"
    if cfg["strip_numbers"]:
        s += "_nonum"
    if not cfg["lowercase"]:
        s += "_cased"
    return s


def build_sparse_vectorizer(cfg: dict | None = None):
    """Bag-of-Words / TF-IDF vectoriser built from a config dict.

    The vectoriser does its own lower-casing / stop-word filtering / number
    stripping (same options as :func:`clean_text`) so it can be fitted directly
    on the artefact-repaired text. With ``char_ngrams`` set, a character
    ``char_wb`` TF-IDF branch is concatenated through a ``FeatureUnion``.
    """
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    cfg = {**DEFAULT_SPARSE_CFG, **(cfg or {})}
    token_pattern = r"(?u)\b[^\W\d_][^\W\d_]+\b" if cfg["strip_numbers"] else r"(?u)\b\w\w+\b"
    common = dict(lowercase=cfg["lowercase"],
                  stop_words="english" if cfg["remove_stopwords"] else None,
                  ngram_range=tuple(cfg["ngram_range"]), min_df=cfg["min_df"], max_df=cfg["max_df"],
                  max_features=cfg["max_features"], token_pattern=token_pattern, dtype=np.float32)
    if cfg["vectorizer"] == "bow":
        word = CountVectorizer(**common)
    elif cfg["vectorizer"] == "tfidf":
        word = TfidfVectorizer(sublinear_tf=cfg["sublinear_tf"], **common)
    else:
        raise ValueError(f"Unknown vectorizer: {cfg['vectorizer']}")
    if not cfg["char_ngrams"]:
        return word
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(cfg["char_ngrams"]),
                           lowercase=cfg["lowercase"], min_df=cfg["char_min_df"],
                           max_features=cfg["char_max_features"],
                           sublinear_tf=cfg["sublinear_tf"], dtype=np.float32)
    return FeatureUnion([("word", word), ("char", char)])


def save_sparse(matrix, name: str):
    """Save a scipy sparse matrix to ``features/<name>.npz`` (too large for a dense .npy)."""
    import scipy.sparse as sp

    path = config.FEATURES_DIR / f"{name}.npz"
    sp.save_npz(path, sp.csr_matrix(matrix))
    print(f"saved {utils.rel(path):<48} shape={matrix.shape} "
          f"nnz={matrix.nnz:,} {path.stat().st_size / 1e6:,.1f} MB")
    return path


# --------------------------------------------------------------------------- #
# GloVe
# --------------------------------------------------------------------------- #
# GloVe-style tokens: "don't" -> "do" + "n't", "fed's" -> "fed" + "'s", numbers kept whole
GLOVE_TOKEN_PATTERN = r"[a-z]+(?=n't)|n't|'[a-z]+|[a-z]+|\d+(?:\.\d+)?"


def load_glove(path, max_words: int | None = None) -> tuple[dict, np.ndarray]:
    """Read GloVe vectors from a (gzipped) text file without gensim.

    Supports the word2vec text format (first line ``<n_words> <dim>``) and the
    plain GloVe format (no header). Returns ``(word -> row index, float32 matrix)``.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    vocab: dict[str, int] = {}
    rows: list[np.ndarray] = []
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        first = f.readline().rstrip("\n").split(" ")
        if len(first) > 2:                      # no header: the first line is already a vector
            vocab[first[0]] = 0
            rows.append(np.asarray(first[1:], dtype=np.float32))
        for line in f:
            if max_words is not None and len(rows) >= max_words:
                break
            word, _, rest = line.rstrip("\n").partition(" ")
            if not word or word in vocab:       # keep the first (most frequent) occurrence
                continue
            vec = np.asarray(rest.split(" "), dtype=np.float32)
            if rows and vec.shape[0] != rows[0].shape[0]:
                continue                        # malformed line
            vocab[word] = len(rows)             # indices stay contiguous
            rows.append(vec)
    vectors = np.vstack(rows).astype(np.float32)
    return vocab, vectors


def _glove_counts(texts, vocab: dict):
    from sklearn.feature_extraction.text import CountVectorizer

    vec = CountVectorizer(vocabulary=vocab, lowercase=True, token_pattern=GLOVE_TOKEN_PATTERN,
                          dtype=np.float32)
    return vec.transform(texts)


def glove_idf(train_texts, vocab: dict) -> np.ndarray:
    """Smoothed IDF weight of every GloVe word, estimated on the training texts only."""
    counts = _glove_counts(train_texts, vocab)
    df = np.asarray((counts > 0).sum(axis=0)).ravel()
    n = counts.shape[0]
    return (np.log((1 + n) / (1 + df)) + 1).astype(np.float32)


def glove_mean_embed(texts, vocab: dict, vectors: np.ndarray, tfidf_weights=None) -> np.ndarray:
    """Document embedding = (weighted) mean of the GloVe vectors of its in-vocabulary words.

    ``tfidf_weights``: optional per-word IDF array from :func:`glove_idf`; the
    mean is then weighted by ``tf * idf``. Documents without any known word get
    a zero vector.
    """
    import scipy.sparse as sp

    counts = _glove_counts(texts, vocab).tocsr()
    if tfidf_weights is not None:
        counts = counts @ sp.diags(np.asarray(tfidf_weights, dtype=np.float32))
    total = np.asarray(counts.sum(axis=1)).ravel()
    emb = np.asarray(counts @ vectors, dtype=np.float32)
    return emb / np.maximum(total, 1e-9)[:, None]


def glove_oov_stats(texts, vocab: dict) -> dict:
    """Out-of-vocabulary rate of the GloVe vocabulary at token and at word-type level."""
    from collections import Counter

    pat = re.compile(GLOVE_TOKEN_PATTERN)
    counter: Counter = Counter()
    for t in texts:
        counter.update(pat.findall(t.lower()))
    n_tokens = sum(counter.values())
    oov = {w: c for w, c in counter.items() if w not in vocab}
    return {"n_tokens": n_tokens, "n_types": len(counter),
            "oov_token_rate": sum(oov.values()) / max(n_tokens, 1),
            "oov_type_rate": len(oov) / max(len(counter), 1),
            "top_oov": [w for w, _ in Counter(oov).most_common(15)]}


# --------------------------------------------------------------------------- #
# Transformer embeddings
# --------------------------------------------------------------------------- #
def transformer_embed(texts, model_name: str, pooling="mean", max_len: int = 128,
                      batch_size: int = 128, device: str | None = None, normalize: bool = False,
                      progress: bool = True):
    """Sentence embeddings from a frozen pretrained Transformer.

    ``pooling``: ``"mean"`` (attention-masked mean of the last hidden states),
    ``"cls"`` (first token), or a list of both - then a dict ``{pooling: array}``
    is returned from a single forward pass. Texts are sorted by length so every
    batch is padded as little as possible; runs under ``torch.inference_mode``
    with mixed precision on GPU. Returns float32 arrays in the original order.
    """
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModel, AutoTokenizer

    device = device or config.get_device()
    poolings = [pooling] if isinstance(pooling, str) else list(pooling)
    texts = list(texts)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    order = np.argsort([len(t) for t in texts])[::-1]
    out = {p: None for p in poolings}
    use_amp = device == "cuda"
    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), batch_size), desc=f"embed {model_name}",
                          disable=not progress, leave=False):
            idx = order[start:start + batch_size]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                hidden = model(**enc).last_hidden_state
            hidden = hidden.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            for p in poolings:
                if p == "mean":
                    emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                elif p == "cls":
                    emb = hidden[:, 0]
                else:
                    raise ValueError(f"Unknown pooling: {p}")
                if normalize:
                    emb = torch.nn.functional.normalize(emb, dim=-1)
                emb = emb.cpu().numpy().astype(np.float32)
                if out[p] is None:
                    out[p] = np.zeros((len(texts), emb.shape[1]), dtype=np.float32)
                out[p][idx] = emb
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out[poolings[0]] if isinstance(pooling, str) else out
