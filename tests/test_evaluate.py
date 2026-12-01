import json

import numpy as np
import pandas as pd
import pytest

from modules import config, data, eda, evaluate, utils


def test_evaluate_binary_and_multiclass():
    y = np.array([0, 0, 1, 1, 1, 0])
    pred = np.array([0, 1, 1, 1, 0, 0])
    m = evaluate.evaluate(y, pred, y_score=np.array([0.1, 0.6, 0.9, 0.8, 0.4, 0.2]))
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["f1_pos"] == pytest.approx(2 / 3) and m["roc_auc"] == pytest.approx(8 / 9)
    assert set(evaluate.METRIC_COLUMNS) <= set(m)
    assert np.isnan(evaluate.evaluate(y, pred)["roc_auc"])

    y3, p3 = np.array([0, 1, 2, 2, 1, 0]), np.array([0, 1, 2, 1, 1, 0])
    m3 = evaluate.evaluate(y3, p3)
    assert np.isnan(m3["f1_pos"]) and np.isnan(m3["roc_auc"]) and m3["accuracy"] == pytest.approx(5 / 6)
    proba = np.eye(3)[p3] * 0.8 + 0.2 / 3
    assert 0.5 < evaluate.evaluate(y3, p3, proba)["roc_auc"] <= 1.0


def test_results_logger_no_duplicate_rows():
    log = evaluate.ResultsLogger("demo", reset=True)
    metrics = {"accuracy": 0.9, "f1_macro": 0.88, "f1_macro_std": 0.01}
    log.log("E1", "tfidf", "logreg", {"C": 1.0}, metrics, fit_time=1.5, predict_time=0.1, split="cv")
    log.log("E1", "tfidf", "logreg", {"C": 1.0}, {**metrics, "accuracy": 0.95}, split="cv")   # same key
    log.log("E1", "tfidf", "logreg", {"C": 2.0}, metrics, split="cv")
    log.log("E1", "tfidf", "logreg", {"C": 1.0}, metrics, split="test")
    df = log.to_frame()
    assert len(df) == 3 and list(df.columns[:len(evaluate.RESULT_COLUMNS)]) == evaluate.RESULT_COLUMNS
    assert df.loc[(df["params"] == '{"C": 1.0}') & (df["split"] == "cv"), "accuracy"].item() == 0.95
    assert "f1_macro_std" in df.columns
    path = log.save(verbose=False)
    assert path == config.RESULTS_DIR / "demo_results.csv"

    # re-opening (reset=False) and logging the same experiments again must not duplicate rows
    again = evaluate.ResultsLogger("demo")
    assert len(again.to_frame()) == 3
    again.log("E1", "tfidf", "logreg", {"C": 1.0}, {**metrics, "accuracy": 0.5}, split="cv")
    again.log("E2", "bow", "nb", None, metrics, split="val")
    again.save(verbose=False)
    back = pd.read_csv(path)
    assert len(back) == 4 and not back.duplicated(evaluate.KEY_COLUMNS).any()
    assert len(evaluate.ResultsLogger("demo", reset=True).to_frame()) == 0
    assert len(again.view("E1", split="cv")) == 2 and len(again.view(["E1", "E2"])) == 4


def test_reports_and_plots():
    y = np.array([0, 1, 2, 2, 1, 0, 2, 1])
    pred = np.array([0, 1, 2, 1, 1, 0, 2, 0])
    labels = ["a", "b", "c"]
    fig = evaluate.plot_confusion(y, pred, labels, save_as="cm.png")
    assert (config.FIG_DIR / "cm.png").exists() and len(fig.axes) >= 2
    rep = evaluate.save_classification_report(y, pred, labels, "report_demo", verbose=False)
    assert rep["a"]["support"] == 2
    assert (config.RESULTS_DIR / "report_demo.txt").exists()
    saved = json.loads((config.RESULTS_DIR / "report_demo.json").read_text())
    assert saved["accuracy"] == pytest.approx(0.75)
    df = pd.DataFrame({"model": ["x", "y"], "feature": ["f", "g"], "acc": [0.8, 0.9], "sd": [0.01, 0.02]})
    evaluate.compare_bar(df, metric="acc", by=["model", "feature"], err="sd", save_as="bar.png")
    evaluate.plot_roc(np.array([0, 1, 1, 0]), {"m": np.array([0.2, 0.9, 0.6, 0.4])}, save_as="roc.png")
    history = [{"epoch": 1, "train_loss": 1.0, "val_loss": 1.1, "val_f1": 0.5},
               {"epoch": 2, "train_loss": 0.6, "val_loss": 0.9, "val_f1": 0.7}]
    evaluate.plot_history(history, save_as="hist.png")
    for name in ("bar.png", "roc.png", "hist.png"):
        assert (config.FIG_DIR / name).stat().st_size > 1000


def test_stratified_split_is_reproducible_and_saved():
    y = np.array([0] * 60 + [1] * 30 + [2] * 10)
    s1 = data.stratified_split(y, test_size=0.2, val_size=0.1, name="demo")
    s2 = data.stratified_split(y, test_size=0.2, val_size=0.1)
    for k in ("train", "val", "test"):
        np.testing.assert_array_equal(s1[k], s2[k])
    all_idx = np.concatenate([s1["train"], s1["val"], s1["test"]])
    assert sorted(all_idx.tolist()) == list(range(100))                 # disjoint and complete
    assert len(s1["test"]) == 20 and np.bincount(y[s1["test"]]).tolist() == [12, 6, 2]
    saved = json.loads((config.SPLITS_DIR / "demo.json").read_text())
    assert saved["test"] == s1["test"].tolist() and saved["seed"] == config.SEED
    only_val = data.stratified_split(y, test_size=None, val_size=0.1)
    assert len(only_val["test"]) == 0 and len(only_val["val"]) == 10
    sub = data.stratified_subsample(y, 50)
    assert len(sub) == 50 and np.bincount(y[sub]).tolist() == [30, 15, 5]
    assert len(data.stratified_subsample(y, 1000)) == 100


def test_utils_npy_json_timer(tmp_path):
    arr = np.linspace(-3, 3, 12, dtype=np.float32).reshape(3, 4)
    path = utils.save_npy(arr, "demo_feat", verbose=False)
    assert np.load(path).dtype == np.float16 and utils.load_npy("demo_feat").dtype == np.float32
    np.testing.assert_allclose(utils.load_npy("demo_feat"), arr, atol=1e-3)
    with pytest.warns(UserWarning):
        big = utils.save_npy(np.array([1e6, 2.0]), "demo_big", verbose=False)
    assert np.load(big).dtype == np.float32                              # no silent overflow to inf
    y_path = utils.save_npy(np.array([1, 2, 3]), "demo_y", dtype="int8", verbose=False)
    assert np.load(y_path).dtype == np.int8
    assert set(utils.list_features("demo")["file"]) == {"demo_feat.npy", "demo_big.npy", "demo_y.npy"}
    p = utils.save_json({"a": np.float32(1.5), "b": np.arange(3), "c": (1, 2)}, "x.json", verbose=False)
    assert utils.load_json("x.json") == {"a": 1.5, "b": [0, 1, 2], "c": [1, 2]}
    assert p.parent == config.RESULTS_DIR
    with utils.timer() as t:
        sum(range(1000))
    assert t.seconds >= 0 and float(t) == t.seconds
    assert utils.set_seed(7) == 7
    a = np.random.rand()
    utils.set_seed(7)
    assert np.random.rand() == a


def test_download_skips_existing_file_and_extracts(tmp_path):
    import zipfile

    f = tmp_path / "file.bin"
    f.write_bytes(b"abc")
    assert data.download("http://invalid.invalid/none", f) == f          # exists -> no network access
    assert data.md5sum(f) == "900150983cd24fb0d6963f7d28e17f72"
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("inner/x.txt", "hello")
    out = data.extract(z, tmp_path / "out")
    assert (out / "inner" / "x.txt").read_text() == "hello"
    with pytest.raises(ValueError):
        data.extract(f, tmp_path / "out2")


def test_eda_helpers_run():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.integers(0, 5, 200).astype(float),
                       "c": rng.choice(["x", "y", None], 200), "t": rng.integers(0, 2, 200)})
    df.loc[:9, "a"] = np.nan
    mt = eda.missing_table(df)
    assert mt.loc["a", "n_missing"] == 10 and "b" not in mt.index
    assert "pct_outlier_iqr" in eda.describe_numeric(df).columns
    for fig in (eda.plot_missing(df, save_as="m.png"), eda.plot_numeric_dists(df, ["a", "b"], hue="t"),
                eda.plot_boxplots(df, ["a", "b"]), eda.plot_target_by_category(df, "c", "t"),
                eda.plot_target_by_categories(df, ["c", "b"], "t"), eda.plot_corr(df),
                eda.plot_class_balance(df["t"], labels=["no", "yes"])):
        assert fig is not None
    assert (config.FIG_DIR / "m.png").exists()
    texts = ["the cat sat on the mat", "dogs chase cats", "a very long sentence about markets and stocks"] * 5
    labels = np.array([0, 1, 2] * 5)
    stats = eda.text_length_stats(texts, labels, ["a", "b", "c"])
    assert stats.loc["all", "n_docs"] == 15 and stats.loc["b", "words_mean"] == 3
    assert eda.top_ngrams(texts, n=1, k=3)["count"].iloc[0] == 5
    assert eda.vocab_stats(texts)["vocab_size"].iloc[0] > 5
    assert eda.plot_length_hist(texts, labels, ["a", "b", "c"]) is not None
    assert eda.plot_top_ngrams_by_class(texts, labels, ["a", "b", "c"], n=1, k=3) is not None
    emb = rng.normal(size=(60, 20)) + np.repeat(np.arange(3), 20)[:, None] * 5
    assert eda.plot_embedding_2d(emb, np.repeat(np.arange(3), 20), ["a", "b", "c"]) is not None
