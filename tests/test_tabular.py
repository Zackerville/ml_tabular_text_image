import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from modules import evaluate, tabular, utils

CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)


@pytest.fixture(scope="module")
def clean(hotel_df):
    return tabular.clean_hotel(hotel_df, verbose=False)


def test_clean_drops_leakage_and_duplicates(hotel_df, clean):
    X, y = clean
    for col in tabular.LEAKAGE_COLS + tabular.POTENTIAL_LEAKAGE_COLS + ["company", "arrival_date_year",
                                                                       tabular.TARGET]:
        assert col not in X.columns
    assert len(X) == len(y) and set(np.unique(y)) <= {0, 1}
    assert not X.assign(_y=y.to_numpy()).duplicated().any()
    assert not X.isna().any().any()
    log = X.attrs["cleaning_log"]
    assert log["rows_raw"] == len(hotel_df)
    assert log["rows_after_exact_dedup"] == len(hotel_df) - 100
    assert log["rows_no_guest"] == 1 and log["rows_bad_adr"] == 2
    assert {"has_company", "has_agent", "arrival_weekday"} <= set(X.columns)
    assert "none" in set(X["agent"]) and "Undefined" not in set(X["meal"])
    assert X["arrival_date_month"].between(1, 12).all()


def test_reservation_status_can_never_be_kept(hotel_df):
    with pytest.raises(ValueError):
        tabular.clean_hotel(hotel_df, drop_leakage=False)
    X, _ = tabular.clean_hotel(hotel_df, drop_potential_leakage=False, drop_duplicates=False, verbose=False)
    assert not any(c.startswith("reservation_status") for c in X.columns)


def test_ablation_variants_share_rows(hotel_df, clean):
    X, y = clean
    X_leak, y_leak = tabular.clean_hotel(hotel_df, drop_potential_leakage=False, fill_missing=False,
                                         verbose=False)
    assert len(X_leak) == len(X) and (y_leak.to_numpy() == y.to_numpy()).all()
    assert set(tabular.POTENTIAL_LEAKAGE_COLS) <= set(X_leak.columns)
    assert X_leak["children"].isna().sum() > 0 or X_leak["country"].isna().sum() > 0
    X_dup, _ = tabular.clean_hotel(hotel_df, drop_duplicates=False, verbose=False)
    assert len(X_dup) > len(X)


def test_engineer_features_is_pure(clean):
    X, _ = clean
    before = X.copy()
    out = tabular.engineer_features(X)
    pd.testing.assert_frame_equal(X, before)
    for col in ["total_nights", "total_guests", "is_family", "weekend_ratio", "adr_per_guest",
                "has_prev_cancel", "prev_cancel_ratio", "lead_time_log", "is_weekend_arrival", "season"]:
        assert col in out.columns
    assert np.isfinite(out.select_dtypes("number").to_numpy()).all()
    assert "room_changed" not in out.columns          # only exists in the leakage ablation
    # works on a column subset too (e.g. inside an ablation)
    assert "total_nights" in tabular.engineer_features(X[["stays_in_weekend_nights",
                                                          "stays_in_week_nights"]]).columns


PREP_GRID = list(itertools.product(
    ["median", "mean", "knn"], ["most_frequent", "constant"],
    ["onehot", "ordinal", "frequency", "target"],
    [("standard", (0, 1)), ("minmax", (0, 1)), ("minmax", (-1, 1)), ("robust", (0, 1)), (None, (0, 1))],
    [None, 0.95]))


def test_every_preprocessing_combination_fits(hotel_df):
    """All imputer x encoder x scaler x PCA combinations: fit/predict works, no NaN reaches the model."""
    X, y = tabular.clean_hotel(hotel_df, drop_potential_leakage=False, fill_missing=False, verbose=False)
    Xtr, Xte, ytr = X.iloc[:1500], X.iloc[1500:], y.iloc[:1500]
    assert Xtr.isna().any().any()                     # there really is something to impute
    for num_imp, cat_imp, enc, (scaler, rng), pca in PREP_GRID:
        cfg = tabular.make_cfg(num_imputer=num_imp, cat_imputer=cat_imp, encoder=enc, scaler=scaler,
                               minmax_range=rng, pca=pca, model="naive_bayes")
        pipe = tabular.build_pipeline(cfg).fit(Xtr, ytr)
        Z = pipe[:-1].transform(Xte)
        assert np.isfinite(np.asarray(Z, dtype=float)).all(), tabular.describe_cfg(cfg)
        assert pipe.predict(Xte).shape == (len(Xte),)
        if scaler == "minmax" and pca is None:
            Ztr = np.asarray(pipe[:-1].transform(Xtr))
            assert Ztr.min() >= rng[0] - 1e-6 and Ztr.max() <= rng[1] + 1e-6


@pytest.mark.parametrize("model", ["logreg", "linear_svm", "rbf_svm", "random_forest", "hist_gb", "knn",
                                   "naive_bayes"])
def test_every_model_fits(clean, model):
    X, y = clean
    params = {"n_estimators": 20} if model == "random_forest" else {}
    pipe = tabular.build_pipeline(tabular.make_cfg(model=model, model_params=params))
    pipe.fit(X.iloc[:1200], y.iloc[:1200])
    score = tabular.positive_score(pipe, X.iloc[1200:])
    m = evaluate.evaluate(y.iloc[1200:], pipe.predict(X.iloc[1200:]), score)
    assert m["roc_auc"] > 0.6 and 0 <= m["f1_pos"] <= 1


def test_unknown_options_raise():
    with pytest.raises(KeyError):
        tabular.make_cfg(not_an_option=1)
    for bad in ({"scaler": "zzz"}, {"encoder": "zzz"}, {"num_imputer": "zzz"}, {"model": "zzz"}):
        with pytest.raises(ValueError):
            tabular.build_pipeline({**tabular.DEFAULT_CFG, **bad})


def test_rare_grouper_and_frequency_encoder_learn_from_fit_only():
    train = pd.DataFrame({"c": ["a"] * 5 + ["b"] * 3 + ["c"] * 1})
    test = pd.DataFrame({"c": ["a", "c", "zzz"]})
    grouper = tabular.RareCategoryGrouper(top_k=2).fit(train)
    assert grouper.transform(test)[:, 0].tolist() == ["a", "other", "other"]
    freq = tabular.FrequencyEncoder().fit(train)
    np.testing.assert_allclose(freq.transform(test)[:, 0], [5 / 9, 1 / 9, 0.0])


def test_run_experiments_and_tune(clean):
    X, y = clean
    logger = evaluate.ResultsLogger("tabular_test", reset=True)
    grid = tabular.default_grid(quick=True)
    assert {c["experiment"] for c in grid} == {"E1_scaler", "E2_pca", "E3_encoder", "E4_imputer"}
    assert {c["experiment"] for c in tabular.default_grid(False)} == {c["experiment"] for c in grid}
    cfgs = [c for c in grid if c["experiment"] == "E1_scaler"][:2]
    res = tabular.run_experiments(X, y, cfgs, cv=CV, logger=logger, verbose=False)
    assert len(res) == 2 and res["f1_pos_std"].notna().all() and (res["n_features"] > 10).all()
    df = logger.to_frame()
    assert (df["split"] == "cv").all() and df["roc_auc"].between(0.5, 1).all()

    out = tabular.tune_and_cv("logreg", X, y, cv=CV, logger=logger, quick=True, verbose=False)
    assert "C" in out["cfg"]["model_params"] and isinstance(out["cfg"]["model_params"]["C"], float)
    t = tabular.fit_and_test(out["cfg"], X.iloc[:1400], y.iloc[:1400], X.iloc[1400:], y.iloc[1400:],
                             logger=logger)
    assert t["metrics"]["roc_auc"] > 0.6
    assert set(logger.to_frame()["split"]) == {"cv", "test"}
    scores = tabular.oof_scores(out["cfg"], X, y, cv=CV)
    thr, f1 = tabular.best_f1_threshold(y, scores)
    assert scores.shape == (len(y),) and 0 < f1 <= 1 and np.isfinite(thr)


def test_export_feature_matrix(clean):
    X, y = clean
    pre = tabular.build_pipeline(tabular.make_cfg())[:-1].fit(X.iloc[:1400], y.iloc[:1400])
    paths = tabular.export_feature_matrix(pre, X.iloc[:1400], X.iloc[1400:], y.iloc[:1400], y.iloc[1400:])
    Xtr, Xte = utils.load_npy("tabular_hotel_train_X"), utils.load_npy("tabular_hotel_test_X")
    assert Xtr.shape[0] == 1400 and Xtr.shape[1] == Xte.shape[1] and not np.isnan(Xtr).any()
    assert utils.load_npy("tabular_hotel_train_y").shape == (1400,)
    assert paths["feature_names"].exists()
    import json

    assert len(json.loads(paths["feature_names"].read_text(encoding="utf-8"))) == Xtr.shape[1]


def test_inject_missing(clean):
    X, _ = clean
    Xm = tabular.inject_missing(X, ["lead_time", "adr"], frac=0.3, seed=1)
    assert 0.2 < Xm["lead_time"].isna().mean() < 0.4 and not X["lead_time"].isna().any()


def test_torch_mlp_classifier(clean):
    pytest.importorskip("torch")
    X, y = clean
    cfg = tabular.make_cfg(model="mlp", model_params={"max_epochs": 3, "hidden": (32,), "device": "cpu"})
    pipe = tabular.build_pipeline(cfg).fit(X.iloc[:1200], y.iloc[:1200])
    proba = pipe.predict_proba(X.iloc[1200:])
    assert proba.shape == (len(X) - 1200, 2) and np.allclose(proba.sum(axis=1), 1, atol=1e-5)
    assert len(pipe.named_steps["model"].history_) <= 3
