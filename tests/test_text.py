import gzip

import numpy as np
import pytest

from modules import text_features as tf
from modules import text_models as tm
from modules import utils

DOCS = [
    "Oil prices rise as stocks fall on Wall Street",
    "Stocks rally after the central bank cuts interest rates",
    "The striker scored twice as the squad won the cup final",
    "Coach praises players after a narrow win in the league",
    "New smartphone chip makes software run faster",
    "Scientists launch a satellite to study the climate",
    "President meets foreign leaders for peace talks",
    "Election results spark protests in the capital",
] * 6
LABELS = np.array([2, 2, 1, 1, 3, 3, 0, 0] * 6)


@pytest.mark.parametrize("raw, expected", [
    ("Fed #39;s rate; it #39;s up", "fed's rate; it's up"),
    ("He said quot;no quot; twice", 'he said "no " twice'),
    ("&lt;b&gt;Bold&lt;/b&gt; news", "bold news"),
    ("first line\\second line", "first line second line"),
    ("costs #36;5 million", "costs $5 million"),
    ("AT amp;T and R&amp;D", "at &t and r&d"),
    ("see http://example.com/a?b=1 now", "see url now"),
    ('&lt;A HREF="http://x.y/z"&gt;Link&lt;/A&gt;   text', "link text"),
    ("  many   spaces \n here ", "many spaces here"),
])
def test_clean_text_repairs_artefacts(raw, expected):
    assert tf.clean_text(raw) == expected


def test_clean_text_options():
    s = "The Fed #39;s 3 big cuts in 2004 are NOT over"
    assert tf.clean_text(s, lowercase=False).startswith("The Fed's 3 big")
    assert tf.clean_text(s, strip_numbers=True) == "the fed's big cuts in are not over"
    no_stop = tf.clean_text(s, remove_stopwords=True).split()
    assert "the" not in no_stop and "fed's" in no_stop and "cuts" in no_stop
    assert tf.clean_text(None) == "" and tf.clean_text(123) == "123"
    assert tf.clean_texts(["A  b", "C"]) == ["a b", "c"]


def test_artefact_counts():
    counts = tf.artefact_counts(["a #39;s", "b quot;", "plain", "x\\y"])
    assert counts["#39; (apostrophe)"] == 1 and counts["quot;"] == 1 and counts["backslash"] == 1


@pytest.mark.parametrize("cfg", [
    {"vectorizer": "bow", "ngram_range": (1, 1), "min_df": 1},
    {"vectorizer": "tfidf", "ngram_range": (1, 2), "min_df": 1},
    {"vectorizer": "tfidf", "ngram_range": (1, 2), "min_df": 1, "remove_stopwords": True},
    {"vectorizer": "tfidf", "ngram_range": (1, 1), "min_df": 1, "max_features": 10},
    {"vectorizer": "tfidf", "ngram_range": (1, 2), "min_df": 1, "char_ngrams": (2, 4), "char_min_df": 1},
])
def test_sparse_vectorizer_and_classifiers(cfg):
    vec = tf.build_sparse_vectorizer(cfg)
    X = vec.fit_transform(DOCS)
    assert X.shape[0] == len(DOCS) and X.dtype == np.float32 and X.min() >= 0
    if cfg.get("max_features"):
        assert X.shape[1] == cfg["max_features"]
    if cfg.get("remove_stopwords"):
        assert "the" not in vec.vocabulary_
    assert isinstance(tf.describe_sparse_cfg(cfg), str)
    floor = 0.6 if cfg.get("max_features") else 0.9      # 10 features cannot separate everything
    for clf in ("multinomial_nb", "logreg", "linear_svm", "sgd"):
        model, m, pred = tm.fit_eval(clf, {}, X, LABELS, X, LABELS)
        assert m["accuracy"] > floor and pred.shape == LABELS.shape


def test_strip_numbers_in_vectorizer():
    vec = tf.build_sparse_vectorizer({"min_df": 1, "ngram_range": (1, 1), "strip_numbers": True})
    vec.fit(["price 2004 up 39 percent"])
    assert set(vec.vocabulary_) == {"price", "up", "percent"}
    with pytest.raises(ValueError):
        tf.build_sparse_vectorizer({"vectorizer": "zzz"})


def _write_glove(path, header: bool):
    words = {"stocks": [1, 0, 0], "bank": [1, 0, 0], "squad": [0, 1, 0], "win": [0, 1, 0],
             "do": [0, 0, 1], "n't": [0, 0, 2], "stocks ": [9, 9, 9]}
    lines = [f"{w.strip()} " + " ".join(str(float(v)) for v in vec) for w, vec in words.items()]
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8") as f:
        if header:
            f.write(f"{len(lines)} 3\n")
        f.write("\n".join(lines) + "\n")


@pytest.mark.parametrize("name, header", [("glove.gz", True), ("glove.txt", False)])
def test_load_glove_and_mean_embed(tmp_path, name, header):
    path = tmp_path / name
    _write_glove(path, header)
    vocab, vectors = tf.load_glove(path)
    assert vectors.shape == (6, 3) and vectors.dtype == np.float32      # duplicate word skipped
    assert sorted(vocab.values()) == list(range(6))
    np.testing.assert_allclose(vectors[vocab["stocks"]], [1, 0, 0])
    assert len(tf.load_glove(path, max_words=2)[0]) == 2

    texts = ["Stocks bank", "squad win win", "nothing known here", "don't"]
    emb = tf.glove_mean_embed(texts, vocab, vectors)
    np.testing.assert_allclose(emb[0], [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(emb[1], [0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(emb[2], [0, 0, 0], atol=1e-6)            # all OOV -> zero vector
    np.testing.assert_allclose(emb[3], [0, 0, 1.5], atol=1e-6)          # "do" + "n't"

    idf = tf.glove_idf(texts, vocab)
    assert idf.shape == (6,) and (idf > 0).all()
    weighted = tf.glove_mean_embed(["stocks squad squad"], vocab, vectors, tfidf_weights=idf)
    assert weighted.shape == (1, 3) and abs(weighted.sum() - 1) < 1e-5
    stats = tf.glove_oov_stats(texts, vocab)
    assert 0 < stats["oov_token_rate"] < 1 and "nothing" in stats["top_oov"]


def test_tune_on_val_logs_and_selects():
    from modules import evaluate

    X = tf.build_sparse_vectorizer({"min_df": 1}).fit_transform(DOCS)
    logger = evaluate.ResultsLogger("text_test", reset=True)
    best = tm.tune_on_val("multinomial_nb", {"alpha": [0.01, 1.0]}, X, LABELS, X, LABELS, logger=logger,
                          experiment="T1", feature="tfidf", verbose=False)
    assert len(best["table"]) == 2 and best["params"]["alpha"] in (0.01, 1.0)
    m, pred = tm.test_eval(best, X, LABELS, logger=logger, experiment="T1_test")
    df = logger.to_frame()
    assert (df["split"] == "val").sum() == 2 and (df["split"] == "test").sum() == 1
    assert tm.expand_grid({"a": [1, 2], "b": [3]}) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]
    assert tm.expand_grid(None) == [{}]
    dense = np.random.default_rng(0).normal(size=(len(DOCS), 8)) + LABELS[:, None]
    params = {"max_iter": 300, "hidden_layer_sizes": (16,), "early_stopping": False, "batch_size": 16}
    model, m, _ = tm.fit_eval("sklearn_mlp", params, dense, LABELS, dense, LABELS, scale=True)
    assert m["accuracy"] > 0.8


def test_torch_mlp_head():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    y = np.repeat(np.array([3, 5, 7, 9]), 60)                 # arbitrary label values
    onehot = (y[:, None] == np.array([3, 5, 7, 9])).repeat(3, axis=1)
    X = rng.normal(size=(len(y), 12)).astype(np.float32) + onehot * 3
    params = {"hidden": (32,), "max_epochs": 30, "batch_size": 32, "device": "cpu"}
    model, m, pred = tm.fit_eval("mlp", params, X, y, X, y, scale=True)
    clf = model[-1]
    assert m["accuracy"] > 0.95 and set(pred) <= {3, 5, 7, 9}
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), 4) and np.allclose(proba.sum(axis=1), 1, atol=1e-5)
    assert clf.classes_.tolist() == [3, 5, 7, 9] and 1 <= clf.n_iter_ <= 30
    assert len(clf.history_) == clf.n_iter_ and 0 < clf.best_val_accuracy_ <= 1


def test_cache_and_splits():
    calls = []

    def fn(n):
        calls.append(n)
        return np.ones((n, 4), dtype=np.float32)

    a = tf.extract_and_cache("text_demo", fn, 5, expected_rows=5)
    b = tf.extract_and_cache("text_demo", fn, 5, expected_rows=5)
    assert calls == [5] and a.shape == b.shape == (5, 4) and b.dtype == np.float32
    tf.extract_and_cache("text_demo", fn, 7, expected_rows=7)           # stale cache -> recomputed
    assert calls == [5, 7]

    arr = np.arange(40, dtype=np.float32).reshape(10, 4)
    idx = {"train": np.arange(6), "val": np.arange(6, 8), "test": np.arange(8, 10)}
    tf.save_splits(arr, "text_x", idx)
    got = tf.load_splits("text_x", expected={"train": 6, "val": 2, "test": 2})
    np.testing.assert_allclose(got["val"], arr[6:8])
    assert tf.load_splits("text_x", expected={"train": 99, "val": 2, "test": 2}) is None
    assert tf.load_splits("text_missing") is None
    assert np.load(utils.feature_path("text_x_train")).dtype == np.float16


# prajjwal1/bert-tiny ships no tokenizer.json, which transformers >= 5 can no longer load without
# sentencepiece, so the smoke test uses the small MiniLM model that the notebook uses anyway.
TINY_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.mark.slow
def test_transformer_embed_small_model():
    pytest.importorskip("torch")
    texts = DOCS[:8]
    out = tf.transformer_embed(texts, TINY_MODEL, pooling=["mean", "cls"], max_len=16,
                               batch_size=3, device="cpu", progress=False)
    assert out["mean"].shape == out["cls"].shape == (8, 384)
    single = tf.transformer_embed(texts, TINY_MODEL, pooling="mean", max_len=16,
                                  batch_size=8, device="cpu", normalize=True, progress=False)
    np.testing.assert_allclose(np.linalg.norm(single, axis=1), 1.0, atol=1e-4)
    # batching / length-sorting must not change the order of the rows
    ref = out["mean"] / np.linalg.norm(out["mean"], axis=1, keepdims=True)
    np.testing.assert_allclose(single, ref, atol=1e-3)
