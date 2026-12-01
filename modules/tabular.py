"""Task 1 - traditional ML pipeline for the Hotel Booking Demand table.

Target: ``is_canceled`` (1 = booking was cancelled).

Design rules:
* every step that learns from data (imputer, rare-category grouping, encoder,
  scaler, PCA) lives inside one ``sklearn.Pipeline`` -> fitted on the train part
  of each CV fold only;
* columns that are (or may be) filled in after the prediction time are removed
  from the main configuration and only re-introduced in an explicit ablation.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.svm import SVC, LinearSVC

from . import config, utils
from .data import stratified_subsample
from .evaluate import evaluate

TARGET = "is_canceled"
# The reservation status *is* the label ("Canceled"/"No-Show"/"Check-Out").
LEAKAGE_COLS = ["reservation_status", "reservation_status_date"]
# Possibly recorded/updated after the moment a prediction would be made.
POTENTIAL_LEAKAGE_COLS = ["assigned_room_type", "country", "booking_changes",
                          "days_in_waiting_list"]
ADR_MAX = 1000.0        # fixed domain threshold (one booking has adr = 5400)
MONTHS = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September",
     "October", "November", "December"])}

SCORING = {"accuracy": "accuracy", "precision_macro": "precision_macro",
           "recall_macro": "recall_macro", "f1_macro": "f1_macro", "f1_pos": "f1",
           "roc_auc": "roc_auc"}

DEFAULT_CFG = {
    "num_imputer": "median",        # median | mean | knn
    "knn_k": 5,
    "cat_imputer": "most_frequent",  # most_frequent | constant
    "encoder": "onehot",            # onehot | ordinal | frequency | target
    "country_top_k": 20,            # keep the k most frequent levels of every categorical column
    "scaler": "standard",           # standard | minmax | robust | None
    "minmax_range": (0, 1),
    "pca": None,                    # None | explained-variance ratio (0.90, 0.95, 0.99)
    "model": "logreg",
    "model_params": {},
}
META_KEYS = ("experiment", "label", "data")


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def _column_transforms(df: pd.DataFrame, fill_missing: bool) -> pd.DataFrame:
    """Row-wise, non-learned column fixes (safe to apply before the split)."""
    out = df.drop(columns=[c for c in LEAKAGE_COLS + [TARGET] if c in df.columns]).copy()

    # arrival month name -> number; weekday of arrival needs the full date
    month = out["arrival_date_month"].map(MONTHS)
    if "arrival_date_year" in out.columns:
        date = pd.to_datetime(dict(year=out["arrival_date_year"], month=month,
                                   day=out["arrival_date_day_of_month"]), errors="coerce")
        out["arrival_weekday"] = date.dt.day_of_week.astype("float64")
    out["arrival_date_month"] = month.astype("float64")

    # agent / company are IDs, not quantities
    out["has_company"] = out["company"].notna().astype(int)
    out["has_agent"] = out["agent"].notna().astype(int)
    agent = out["agent"].map(lambda v: "none" if pd.isna(v) else str(int(v)))
    out["agent"] = agent
    out = out.drop(columns=["company"])

    # 'Undefined' meal means no meal package, i.e. the same as 'SC' (dataset paper)
    out["meal"] = out["meal"].replace("Undefined", "SC")
    if fill_missing:
        out["children"] = out["children"].fillna(0)

    for c in out.columns:  # plain object columns work with every pandas/sklearn version
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out


def clean_hotel(df: pd.DataFrame, drop_duplicates: bool = True, drop_leakage: bool = True,
                drop_potential_leakage: bool = True, drop_year: bool = True,
                fill_missing: bool = True, verbose: bool = True):
    """Clean the raw table and return ``(X, y)``.

    1. ``drop_duplicates``: remove exact duplicate rows of the raw table, then
       rows that are identical on the main-configuration features + target, so
       that no identical record can sit in both train and test. The row set does
       not depend on ``drop_potential_leakage`` -> ablations share one split.
    2. Remove invalid records: no guest at all, ``adr < 0``, ``adr > 1000``.
    3. ``reservation_status*`` are always removed (they encode the label).
    4. ``drop_potential_leakage``: remove ``assigned_room_type``, ``country``,
       ``booking_changes``, ``days_in_waiting_list``.
    5. ``agent``/``company`` -> flags + categorical agent id; month -> number;
       ``arrival_date_year`` dropped (``drop_year``) to avoid learning a yearly trend.
    6. ``fill_missing``: ``children`` NaN -> 0. With ``False`` the NaNs are kept
       for the imputation experiments.
    The step counts are stored in ``X.attrs["cleaning_log"]``.
    """
    if not drop_leakage:
        raise ValueError("reservation_status / reservation_status_date encode the label and "
                         "must never be used as features (drop_leakage must stay True).")
    log = {"rows_raw": int(len(df))}
    df = df.copy()
    if drop_duplicates:
        df = df.drop_duplicates()
    log["rows_after_exact_dedup"] = int(len(df))

    guests = df["adults"].fillna(0) + df["children"].fillna(0) + df["babies"].fillna(0)
    no_guest = guests <= 0
    bad_adr = (df["adr"] < 0) | (df["adr"] > ADR_MAX)
    log["rows_no_guest"] = int(no_guest.sum())
    log["rows_bad_adr"] = int(bad_adr.sum())
    df = df[~(no_guest | bad_adr)].reset_index(drop=True)
    log["rows_after_invalid_removed"] = int(len(df))

    y = df[TARGET].astype(int)
    feat = _column_transforms(df, fill_missing=fill_missing)
    optional = [c for c in POTENTIAL_LEAKAGE_COLS + ["arrival_date_year"] if c in feat.columns]
    main_cols = [c for c in feat.columns if c not in optional]

    if drop_duplicates:
        key = feat[main_cols].copy()
        key["children"] = key["children"].fillna(0)
        key[TARGET] = y.to_numpy()
        keep = ~key.duplicated()
        feat, y = feat[keep], y[keep]
    log["rows_final"] = int(len(feat))

    cols = list(main_cols)
    if not drop_potential_leakage:
        cols += [c for c in POTENTIAL_LEAKAGE_COLS if c in feat.columns]
    if not drop_year and "arrival_date_year" in feat.columns:
        cols.append("arrival_date_year")
    X = feat[cols].reset_index(drop=True)
    y = y.reset_index(drop=True).rename(TARGET)
    log["n_features_raw"] = int(X.shape[1])
    log["positive_rate"] = float(y.mean())
    X.attrs["cleaning_log"] = log
    if verbose:
        print(f"[clean_hotel] rows {log['rows_raw']:,} -> exact dedup {log['rows_after_exact_dedup']:,}"
              f" -> invalid removed {log['rows_after_invalid_removed']:,} -> final {log['rows_final']:,}"
              f" | columns {X.shape[1]} | cancel rate {log['positive_rate']:.4f}")
    return X, y


# --------------------------------------------------------------------------- #
# Feature engineering (pure function -> usable in a FunctionTransformer)
# --------------------------------------------------------------------------- #
def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add row-wise derived features. Learns nothing, so it cannot leak."""
    X = X.copy()
    cols = set(X.columns)
    if {"stays_in_weekend_nights", "stays_in_week_nights"} <= cols:
        nights = X["stays_in_weekend_nights"] + X["stays_in_week_nights"]
        X["total_nights"] = nights
        X["weekend_ratio"] = (X["stays_in_weekend_nights"] / nights.where(nights > 0)).fillna(0.0)
    if {"adults", "children", "babies"} <= cols:
        X["total_guests"] = X["adults"] + X["children"] + X["babies"]
        X["is_family"] = ((X["children"].fillna(0) + X["babies"]) > 0).astype(int)
    if {"adr", "total_guests"} <= set(X.columns):
        X["adr_per_guest"] = X["adr"] / X["total_guests"].clip(lower=1)
    if {"adr", "total_nights"} <= set(X.columns):
        X["stay_cost"] = X["adr"] * X["total_nights"]
    if {"previous_cancellations", "previous_bookings_not_canceled"} <= cols:
        pc, pn = X["previous_cancellations"], X["previous_bookings_not_canceled"]
        X["has_prev_cancel"] = (pc > 0).astype(int)
        X["prev_cancel_ratio"] = pc / (pc + pn + 1)
    if "lead_time" in cols:
        X["lead_time_log"] = np.log1p(X["lead_time"].clip(lower=0))
    if "arrival_weekday" in cols:      # arrival on Friday or Saturday
        X["is_weekend_arrival"] = X["arrival_weekday"].isin([4, 5]).astype(int)
    if "arrival_date_month" in cols:
        m = X["arrival_date_month"].astype(float)
        X["month_sin"] = np.sin(2 * np.pi * m / 12)
        X["month_cos"] = np.cos(2 * np.pi * m / 12)
        season = pd.cut(m % 12, bins=[-1, 2, 5, 8, 11],
                        labels=["winter", "spring", "summer", "autumn"])
        X["season"] = season.astype(object)
    if {"reserved_room_type", "assigned_room_type"} <= cols:   # only in the leakage ablation
        X["room_changed"] = (X["reserved_room_type"] != X["assigned_room_type"]).astype(int)
    return X


def numeric_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]


def categorical_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]


# --------------------------------------------------------------------------- #
# Custom transformers
# --------------------------------------------------------------------------- #
def _as_object_frame(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.astype(object)
    return pd.DataFrame(np.asarray(X, dtype=object))


class _NamedTransformer(TransformerMixin, BaseEstimator):
    """Base class: column-wise transformer that keeps the input feature names."""

    def _remember(self, X):
        self.n_features_in_ = X.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class RareCategoryGrouper(_NamedTransformer):
    """Keep the ``top_k`` most frequent levels of each column, map the rest to ``other``.

    The frequent levels are learned in ``fit`` (train fold only). Levels unseen
    at fit time also become ``other``.
    """

    def __init__(self, top_k: int | None = 20, other: str = "other"):
        self.top_k = top_k
        self.other = other

    def fit(self, X, y=None):
        self._remember(X)
        df = _as_object_frame(X)
        self.keep_ = []
        for c in df.columns:
            counts = df[c].value_counts(dropna=True)
            levels = counts.index if self.top_k is None else counts.index[: self.top_k]
            self.keep_.append(set(levels))
        return self

    def transform(self, X):
        df = _as_object_frame(X)
        out = np.empty(df.shape, dtype=object)
        for j, c in enumerate(df.columns):
            s = df[c]
            out[:, j] = s.where(s.isin(self.keep_[j]) | s.isna(), self.other).to_numpy()
        return out


class FrequencyEncoder(_NamedTransformer):
    """Replace each category by its relative frequency in the training data (unseen -> 0)."""

    def fit(self, X, y=None):
        self._remember(X)
        df = _as_object_frame(X)
        self.maps_ = [df[c].value_counts(normalize=True, dropna=True).to_dict() for c in df.columns]
        return self

    def transform(self, X):
        df = _as_object_frame(X)
        out = np.zeros(df.shape, dtype=np.float64)
        for j, c in enumerate(df.columns):
            out[:, j] = df[c].map(self.maps_[j]).fillna(0.0).to_numpy(dtype=np.float64)
        return out


# --------------------------------------------------------------------------- #
# Deep-learning extension: MLP with a scikit-learn interface
# --------------------------------------------------------------------------- #
class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Binary MLP (Linear-BatchNorm-ReLU-Dropout blocks) trained end-to-end with AdamW.

    A stratified part of the training data (``val_fraction``) is held out
    internally for early stopping, so the estimator can be dropped into the same
    pipeline / cross-validation as the classical models without touching test data.
    """

    def __init__(self, hidden=(256, 128), dropout=0.2, lr=2e-3, weight_decay=1e-4,
                 batch_size=512, max_epochs=60, patience=8, val_fraction=0.1,
                 class_weight=None, random_state=config.SEED, device=None, verbose=0):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.class_weight = class_weight
        self.random_state = random_state
        self.device = device
        self.verbose = verbose

    def _build(self, n_in: int):
        import torch.nn as nn

        layers, d = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(self.dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        import torch
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        device = self.device or config.get_device()
        torch.manual_seed(self.random_state)

        tr, va = train_test_split(np.arange(len(y)), test_size=self.val_fraction, stratify=y,
                                  random_state=self.random_state)
        Xt = torch.from_numpy(X[tr]).to(device)
        yt = torch.from_numpy(y[tr].astype(np.float32)).to(device)
        Xv = torch.from_numpy(X[va]).to(device)
        yv = torch.from_numpy(y[va].astype(np.float32)).to(device)

        model = self._build(X.shape[1]).to(device)
        pos_weight = None
        if self.class_weight == "balanced":
            pos_weight = torch.tensor((len(tr) - y[tr].sum()) / max(y[tr].sum(), 1),
                                      dtype=torch.float32, device=device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = max(1, int(np.ceil(len(tr) / self.batch_size)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr,
                                                    total_steps=steps * self.max_epochs)
        gen = torch.Generator(device="cpu").manual_seed(self.random_state)

        best_auc, best_state, bad = -np.inf, None, 0
        self.history_ = []
        for epoch in range(1, self.max_epochs + 1):
            model.train()
            perm = torch.randperm(len(tr), generator=gen).to(device)
            total = 0.0
            for i in range(steps):
                idx = perm[i * self.batch_size:(i + 1) * self.batch_size]
                if len(idx) < 2:        # BatchNorm needs more than one sample
                    continue
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(Xt[idx]).squeeze(1), yt[idx])
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item() * len(idx)
            model.eval()
            with torch.no_grad():
                logit = model(Xv).squeeze(1)
                val_loss = loss_fn(logit, yv).item()
                val_auc = roc_auc_score(y[va], logit.cpu().numpy())
            self.history_.append({"epoch": epoch, "train_loss": total / len(tr),
                                  "val_loss": val_loss, "val_auc": val_auc})
            if self.verbose:
                print(f"epoch {epoch:3d} train_loss={total / len(tr):.4f} "
                      f"val_loss={val_loss:.4f} val_auc={val_auc:.4f}")
            if val_auc > best_auc + 1e-5:
                best_auc, bad = val_auc, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        self.model_, self.device_, self.best_val_auc_ = model.eval(), device, float(best_auc)
        self.n_epochs_ = len(self.history_)
        return self

    def predict_proba(self, X):
        import torch

        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 8192):
                logit = self.model_(X[i:i + 8192].to(self.device_)).squeeze(1)
                out.append(torch.sigmoid(logit).cpu().numpy())
        p = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Pipeline factory
# --------------------------------------------------------------------------- #
def make_cfg(**overrides) -> dict:
    """``DEFAULT_CFG`` updated with ``overrides`` (unknown keys raise)."""
    cfg = copy.deepcopy(DEFAULT_CFG)
    unknown = set(overrides) - set(cfg) - set(META_KEYS)
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}")
    cfg.update(copy.deepcopy(overrides))
    return cfg


def describe_cfg(cfg: dict) -> str:
    """Short human-readable description of the preprocessing part of a config."""
    cfg = {**DEFAULT_CFG, **cfg}
    scaler = cfg["scaler"] or "none"
    if scaler == "minmax":
        lo, hi = cfg["minmax_range"]
        scaler = f"minmax({lo:g},{hi:g})"
    pca = "none" if not cfg["pca"] else f"{cfg['pca']:g}"
    return (f"imp={cfg['num_imputer']}/{cfg['cat_imputer']}|enc={cfg['encoder']}"
            f"|scaler={scaler}|pca={pca}")


def make_model(name: str, params: dict | None = None):
    """Classifier factory. ``params`` override the defaults below."""
    p = dict(params or {})
    seed = config.SEED
    if name == "logreg":
        return LogisticRegression(**{"C": 1.0, "max_iter": 1000, "random_state": seed, **p})
    if name == "linear_svm":
        return LinearSVC(**{"C": 1.0, "dual": False, "max_iter": 5000, "random_state": seed, **p})
    if name == "rbf_svm":
        return SVC(**{"kernel": "rbf", "C": 1.0, "gamma": "scale", "cache_size": 1000,
                      "random_state": seed, **p})
    if name == "random_forest":
        return RandomForestClassifier(**{"n_estimators": 300, "n_jobs": config.N_JOBS,
                                         "random_state": seed, **p})
    if name == "hist_gb":
        return HistGradientBoostingClassifier(**{
            "max_iter": 1000, "learning_rate": 0.1, "early_stopping": True,
            "validation_fraction": 0.1, "n_iter_no_change": 20, "random_state": seed, **p})
    if name == "knn":
        return KNeighborsClassifier(**{"n_neighbors": 15, "n_jobs": config.N_JOBS, **p})
    if name == "naive_bayes":
        return GaussianNB(**p)
    if name == "mlp":
        return TorchMLPClassifier(**p)
    raise ValueError(f"Unknown model: {name}")


def _target_encoder():
    """``TargetEncoder`` with shuffled internal cross-fitting (the API differs across sklearn versions)."""
    import sklearn
    from sklearn.preprocessing import TargetEncoder

    version = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
    if version >= (1, 9):       # shuffle / random_state moved into the cv splitter
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
        return TargetEncoder(target_type="binary", cv=cv)
    return TargetEncoder(target_type="binary", random_state=config.SEED)


def build_preprocessor(cfg: dict) -> ColumnTransformer:
    """Imputation + encoding for numeric and categorical columns (selected by dtype)."""
    cfg = {**DEFAULT_CFG, **cfg}
    imp = cfg["num_imputer"]
    if imp == "knn":       # distances need comparable scales -> standardise before KNN imputation
        num_steps = [("pre_scale", StandardScaler()),
                     ("imputer", KNNImputer(n_neighbors=cfg.get("knn_k", 5)))]
    elif imp in ("median", "mean"):
        num_steps = [("imputer", SimpleImputer(strategy=imp))]
    else:
        raise ValueError(f"Unknown num_imputer: {imp}")

    if cfg["cat_imputer"] == "most_frequent":
        cat_imp = SimpleImputer(strategy="most_frequent")
    elif cfg["cat_imputer"] == "constant":
        cat_imp = SimpleImputer(strategy="constant", fill_value="missing")
    else:
        raise ValueError(f"Unknown cat_imputer: {cfg['cat_imputer']}")

    enc = cfg["encoder"]
    if enc == "onehot":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    elif enc == "ordinal":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    elif enc == "frequency":
        encoder = FrequencyEncoder()
    elif enc == "target":
        encoder = _target_encoder()      # internal cross-fitting in fit_transform
    else:
        raise ValueError(f"Unknown encoder: {enc}")

    cat_steps = [("imputer", cat_imp),
                 ("rare", RareCategoryGrouper(top_k=cfg["country_top_k"])),
                 ("encoder", encoder)]
    return ColumnTransformer(
        [("num", Pipeline(num_steps), numeric_columns),
         ("cat", Pipeline(cat_steps), categorical_columns)],
        remainder="drop", sparse_threshold=0.0, verbose_feature_names_out=False)


def build_pipeline(cfg: dict) -> Pipeline:
    """Full pipeline: features -> impute/encode -> scale -> PCA -> model, all configurable."""
    cfg = {**DEFAULT_CFG, **cfg}
    s = cfg["scaler"]
    if s in (None, "none"):
        scaler = "passthrough"
    elif s == "standard":
        scaler = StandardScaler()
    elif s == "minmax":
        scaler = MinMaxScaler(feature_range=tuple(cfg["minmax_range"]))
    elif s == "robust":
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unknown scaler: {s}")
    pca = "passthrough"
    if cfg["pca"]:
        pca = PCA(n_components=cfg["pca"], svd_solver="full", random_state=config.SEED)
    return Pipeline([
        ("features", FunctionTransformer(engineer_features, validate=False)),
        ("prep", build_preprocessor(cfg)),
        ("scaler", scaler),
        ("pca", pca),
        ("model", make_model(cfg["model"], cfg.get("model_params"))),
    ])


def feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Names of the columns that reach the model (after encoding / PCA)."""
    pca = fitted_pipeline.named_steps.get("pca")
    if pca is not None and pca != "passthrough":
        return [f"pc{i + 1}" for i in range(pca.n_components_)]
    return [str(n) for n in fitted_pipeline.named_steps["prep"].get_feature_names_out()]


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
# Lighter forest for the structural experiments E1-E4 (relative comparisons only).
GRID_MODEL_PARAMS = {
    "random_forest": {"n_estimators": 60, "max_depth": 16, "min_samples_leaf": 3},
    "hist_gb": {"learning_rate": 0.1},
}


def default_grid(quick: bool = False) -> list[dict]:
    """Experiment list E1-E4. Each item is a pipeline config plus meta keys
    ``experiment``, ``label`` and ``data`` ("main" or "missing" = table that keeps
    ``country`` and the original NaNs, used for the imputation study)."""
    def cfg(experiment, label, model, data="main", **kw):
        return make_cfg(experiment=experiment, label=label, data=data, model=model,
                        model_params=dict(GRID_MODEL_PARAMS.get(model, {})), **kw)

    grid: list[dict] = []
    # E1 - scaler (logistic regression, one-hot, no PCA)
    scalers = [("standard", (0, 1)), ("minmax", (0, 1)), ("minmax", (-1, 1)), ("robust", (0, 1)),
               (None, (0, 1))]
    if quick:
        scalers = [scalers[0], scalers[1], scalers[4]]
    for s, rng in scalers:
        label = "none" if s is None else (f"minmax({rng[0]},{rng[1]})" if s == "minmax" else s)
        grid.append(cfg("E1_scaler", f"scaler={label}", "logreg", scaler=s, minmax_range=rng))
    # E2 - PCA (standard scaler)
    pcas = [None, 0.95] if quick else [None, 0.90, 0.95, 0.99]
    models = ["logreg", "random_forest"] if quick else ["logreg", "linear_svm", "random_forest"]
    for p in pcas:
        for m in models:
            grid.append(cfg("E2_pca", f"pca={'none' if p is None else p}", m, pca=p))
    # E3 - categorical encoder
    encoders = ["onehot", "ordinal"] if quick else ["onehot", "ordinal", "frequency", "target"]
    models = ["logreg", "hist_gb"] if quick else ["logreg", "random_forest", "hist_gb"]
    for e in encoders:
        for m in models:
            grid.append(cfg("E3_encoder", f"encoder={e}", m, encoder=e))
    # E4 - imputation on the table that still has real missing values
    num_imps = ["median", "knn"] if quick else ["median", "mean", "knn"]
    cat_imps = ["most_frequent"] if quick else ["most_frequent", "constant"]
    for ni in num_imps:
        for ci in cat_imps:
            grid.append(cfg("E4_imputer", f"num={ni}|cat={ci}", "logreg", data="missing",
                            num_imputer=ni, cat_imputer=ci))
    return grid


def _outer_jobs(model: str, n_splits: int) -> int:
    """Parallelise over folds unless the model already uses every core itself."""
    if model in ("random_forest", "knn", "hist_gb", "mlp"):
        return 1
    return max(1, min(config.N_JOBS, n_splits))


def make_cv(n_splits: int | None = None) -> StratifiedKFold:
    n = n_splits or (3 if config.QUICK_RUN else 5)
    return StratifiedKFold(n_splits=n, shuffle=True, random_state=config.SEED)


def cv_evaluate(cfg: dict, X, y, cv=None) -> dict:
    """Cross-validate one config; returns mean metrics, ``*_std`` and timings."""
    cv = cv or make_cv()
    pipe = build_pipeline(cfg)
    n_splits = cv.get_n_splits() if hasattr(cv, "get_n_splits") else int(cv)
    res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING,
                         n_jobs=_outer_jobs(cfg.get("model", "logreg"), n_splits))
    out = {}
    for m in SCORING:
        out[m] = float(np.mean(res[f"test_{m}"]))
        out[f"{m}_std"] = float(np.std(res[f"test_{m}"]))
    out["fit_time_s"] = float(np.mean(res["fit_time"]))
    out["predict_time_s"] = float(np.mean(res["score_time"]))
    return out


def n_model_inputs(cfg: dict, X, y) -> int:
    """Number of columns that reach the model (fits the preprocessing once)."""
    pre = build_pipeline(cfg)[:-1]
    return int(pre.fit_transform(X, y).shape[1])


def _log_cv(logger, cfg: dict, res: dict, experiment: str, feature: str, **extra):
    metrics = {k: v for k, v in res.items() if k not in ("fit_time_s", "predict_time_s")}
    params = {"model_params": cfg.get("model_params", {}),
              "pipeline": describe_cfg(cfg), "top_k": cfg.get("country_top_k")}
    return logger.log(experiment=experiment, feature=feature, model=cfg["model"], params=params,
                      metrics=metrics, fit_time=res["fit_time_s"],
                      predict_time=res["predict_time_s"], split="cv", **extra)


def run_experiments(X_train, y_train, configs: list[dict], cv=None, logger=None,
                    count_features: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Cross-validate every config on the training data and log the CV mean and std."""
    cv = cv or make_cv()
    rows = []
    for i, cfg in enumerate(configs, 1):
        with utils.timer() as t:
            res = cv_evaluate(cfg, X_train, y_train, cv=cv)
        extra = {"n_train": int(len(y_train))}
        if count_features:
            extra["n_features"] = n_model_inputs(cfg, X_train, y_train)
        experiment = cfg.get("experiment", "exp")
        feature = cfg.get("label") or describe_cfg(cfg)
        if logger is not None:
            _log_cv(logger, cfg, res, experiment, feature, **extra)
        rows.append({"experiment": experiment, "feature": feature, "model": cfg["model"],
                     **res, **extra})
        if verbose:
            print(f"[{i:>2}/{len(configs)}] {experiment:<11} {feature:<28} {cfg['model']:<14}"
                  f" f1={res['f1_pos']:.4f}±{res['f1_pos_std']:.4f} acc={res['accuracy']:.4f}"
                  f" auc={res['roc_auc']:.4f} ({t.seconds:.0f}s)")
    return pd.DataFrame(rows)


def default_search_space(model: str, quick: bool = False):
    """``(param_distributions, n_iter)`` for the hyper-parameter search of each model.

    ``n_iter`` is budgeted so that the whole notebook stays within the Colab
    time limit on 2 vCPUs.
    """
    from scipy.stats import loguniform

    if model == "logreg":
        space = {"C": loguniform(1e-3, 1e2), "class_weight": [None, "balanced"]}
        n_iter = 8
    elif model == "linear_svm":
        space = {"C": loguniform(1e-3, 1e1), "class_weight": [None, "balanced"]}
        n_iter = 6
    elif model == "rbf_svm":
        space = {"C": loguniform(1e-1, 1e2), "gamma": loguniform(1e-3, 1e-1),
                 "class_weight": [None, "balanced"]}
        n_iter = 6
    elif model == "random_forest":
        space = {"max_depth": [None, 20, 30], "min_samples_leaf": [1, 2, 4],
                 "max_features": ["sqrt", 0.3], "class_weight": [None, "balanced_subsample"]}
        n_iter = 6
    elif model == "hist_gb":
        space = {"learning_rate": loguniform(0.05, 0.3), "max_leaf_nodes": [31, 63, 127],
                 "min_samples_leaf": [10, 20, 50], "l2_regularization": loguniform(1e-3, 10),
                 "class_weight": [None, "balanced"]}
        n_iter = 8
    elif model == "knn":
        space = {"n_neighbors": [5, 15, 31], "weights": ["uniform", "distance"]}
        n_iter = 6
    elif model == "naive_bayes":
        space = {"var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}
        n_iter = 4
    elif model == "mlp":
        space = {"hidden": [(256, 128), (512, 256)], "dropout": [0.1, 0.3]}
        n_iter = 2
    else:
        raise ValueError(f"Unknown model: {model}")
    if quick:
        n_iter = min(n_iter, 3)
    return space, n_iter


def tune(cfg: dict, param_distributions: dict, X, y, cv=None, n_iter: int = 20,
         scoring: str = "f1", n_jobs: int | None = None, refit: bool = False, verbose: int = 0):
    """Hyper-parameter search with cross-validation on the training data only.

    Every candidate is scored on the full metric set (:data:`SCORING`); the
    winner is the one with the best ``scoring`` (``"f1"`` = F1 of the positive
    class). Keys of ``param_distributions`` are model parameters (prefixed with
    ``model__`` automatically) unless they already contain ``__``. A search space
    made only of lists with at most ``n_iter`` combinations runs as a full grid.
    With ``refit=True`` the best pipeline is refitted on all of ``X``.
    Use :func:`search_best` to read the winning parameters and metrics.
    """
    cv = cv or make_cv()
    pipe = build_pipeline(cfg)
    space = {(k if "__" in k else f"model__{k}"): v for k, v in param_distributions.items()}
    key = "f1_pos" if scoring == "f1" else scoring
    if key not in SCORING:
        raise ValueError(f"scoring must be one of {['f1', *SCORING]}")
    if n_jobs is None:
        n_jobs = _outer_jobs(cfg["model"], cv.get_n_splits() * max(n_iter, 1))
    only_lists = all(isinstance(v, (list, tuple)) for v in space.values())
    n_grid = int(np.prod([len(v) for v in space.values()])) if only_lists else None
    common = dict(scoring=SCORING, cv=cv, refit=key if refit else False, n_jobs=n_jobs, verbose=verbose)
    if only_lists and n_grid <= n_iter:
        search = GridSearchCV(pipe, space, **common)
    else:
        search = RandomizedSearchCV(pipe, space, n_iter=n_iter, random_state=config.SEED, **common)
    search.fit(X, y)
    search.selection_metric_ = key
    return search


def search_best(search) -> tuple[dict, dict]:
    """``(model_params, cv_metrics)`` of the best candidate of a :func:`tune` search.

    ``cv_metrics`` has the same keys as :func:`cv_evaluate` (means, ``*_std``, timings).
    """
    r = search.cv_results_
    key = getattr(search, "selection_metric_", "f1_pos")
    i = int(np.argmin(r[f"rank_test_{key}"]))
    params = {k.split("__", 1)[1]: (v.item() if isinstance(v, np.generic) else v)
              for k, v in r["params"][i].items() if k.startswith("model__")}
    metrics = {}
    for m in SCORING:
        metrics[m] = float(r[f"mean_test_{m}"][i])
        metrics[f"{m}_std"] = float(r[f"std_test_{m}"][i])
    metrics["fit_time_s"] = float(r["mean_fit_time"][i])
    metrics["predict_time_s"] = float(r["mean_score_time"][i])
    return params, metrics


def search_table(search, top: int = 10) -> pd.DataFrame:
    """Top candidates of a search: parameters, mean/std of the selection metric, AUC, fit time."""
    r = pd.DataFrame(search.cv_results_)
    key = getattr(search, "selection_metric_", "f1_pos")
    cols = [c for c in r.columns if c.startswith("param_")]
    keep = cols + [f"mean_test_{key}", f"std_test_{key}", "mean_test_roc_auc", "mean_test_accuracy",
                   "mean_fit_time", f"rank_test_{key}"]
    renames = (("param_model__", ""), ("param_", ""), ("mean_test_", ""), ("std_test_", "std_"),
               ("rank_test_", "rank_"))

    def short(col: str) -> str:
        for old, new in renames:
            col = col.replace(old, new)
        return col

    out = r[keep].rename(columns=short)
    return out.sort_values(f"rank_{key}").head(top).reset_index(drop=True)


def tune_and_cv(model: str, X, y, base_cfg: dict | None = None, cv=None, logger=None,
                experiment: str = "E5_model", search_rows: int | None = None,
                fit_rows: int | None = None, search_folds: int | None = None,
                final_params: dict | None = None, quick: bool = False, verbose: bool = True) -> dict:
    """Tune one model with cross-validation on the training data and log its CV metrics.

    The logged ``split="cv"`` row holds the mean and std over the search folds of
    the winning candidate (all metrics are computed during the search, so no
    extra CV pass is needed).

    * ``search_rows``: run the search on a stratified subsample (expensive
      models); ``search_folds``: number of folds used by the search.
    * ``fit_rows``: cap on the rows used to fit the final model (kernel SVM is
      roughly O(n^2)); returned as ``fit_idx`` for :func:`fit_and_test`.
    * ``final_params``: parameters applied after the search (e.g. more trees).
    """
    cv = cv or make_cv()
    search_cv = make_cv(search_folds) if search_folds else cv
    base = make_cfg(model=model, **(base_cfg or {}))
    space, n_iter = default_search_space(model, quick=quick)
    s_idx = stratified_subsample(y, search_rows or len(y))
    with utils.timer() as t_search:
        search = tune(base, space, X.iloc[s_idx], y.iloc[s_idx], cv=search_cv, n_iter=n_iter)
    best_params, res = search_best(search)
    params = {**base["model_params"], **best_params, **(final_params or {})}
    cfg = {**base, "model_params": params}
    f_idx = stratified_subsample(y, fit_rows or len(y))
    if logger is not None:
        _log_cv(logger, cfg, res, experiment, describe_cfg(cfg), n_train=int(len(s_idx)),
                cv_folds=int(search_cv.get_n_splits()), n_candidates=int(len(search.cv_results_["params"])),
                search_time_s=t_search.seconds)
    if verbose:
        print(f"{model:<14} search {t_search.seconds:5.0f}s ({len(s_idx):,} rows x "
              f"{search_cv.get_n_splits()} folds) | CV f1={res['f1_pos']:.4f}±{res['f1_pos_std']:.4f}"
              f" acc={res['accuracy']:.4f} auc={res['roc_auc']:.4f}")
        print(f"{'':<14} params={params}")
    return {"model": model, "cfg": cfg, "cv": res, "fit_idx": f_idx, "search": search,
            "search_time_s": t_search.seconds, "n_search": int(len(s_idx))}


def fit_and_test(cfg: dict, X_train, y_train, X_test, y_test, logger=None,
                 experiment: str = "E5_model", feature: str | None = None,
                 threshold: float | None = None, model_label: str | None = None) -> dict:
    """Fit the pipeline on the training data and evaluate it once on the test set.

    ``threshold`` (chosen beforehand on out-of-fold train predictions) replaces
    the default decision rule when given.
    """
    pipe = build_pipeline(cfg)
    with utils.timer() as t_fit:
        pipe.fit(X_train, y_train)
    with utils.timer() as t_pred:
        score = positive_score(pipe, X_test)
        pred = pipe.predict(X_test) if threshold is None else (score >= threshold).astype(int)
    metrics = evaluate(y_test, pred, score)
    if logger is not None:
        params = {"model_params": cfg.get("model_params", {}), "pipeline": describe_cfg(cfg),
                  "top_k": cfg.get("country_top_k")}
        if threshold is not None:
            params["threshold"] = round(float(threshold), 4)
        logger.log(experiment=experiment, feature=feature or describe_cfg(cfg),
                   model=model_label or cfg["model"], params=params, metrics=metrics,
                   fit_time=t_fit.seconds, predict_time=t_pred.seconds, split="test",
                   n_train=int(len(y_train)))
    return {"pipeline": pipe, "metrics": metrics, "y_pred": pred, "y_score": score,
            "fit_time_s": t_fit.seconds}


# --------------------------------------------------------------------------- #
# Final evaluation helpers
# --------------------------------------------------------------------------- #
def positive_score(model, X) -> np.ndarray:
    """Score of the positive class (probability if available, else decision function)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def oof_scores(cfg: dict, X, y, cv=None) -> np.ndarray:
    """Out-of-fold positive-class scores on the training data (for threshold selection)."""
    cv = cv or make_cv()
    pipe = build_pipeline(cfg)
    method = "predict_proba" if hasattr(pipe.named_steps["model"], "predict_proba") \
        else "decision_function"
    n_jobs = _outer_jobs(cfg["model"], cv.get_n_splits())
    out = cross_val_predict(pipe, X, y, cv=cv, method=method, n_jobs=n_jobs)
    return out[:, 1] if out.ndim == 2 else out


def best_f1_threshold(y_true, scores) -> tuple[float, float]:
    """Threshold maximising F1 of the positive class; returns ``(threshold, f1)``."""
    from sklearn.metrics import precision_recall_curve

    p, r, thr = precision_recall_curve(y_true, scores)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    k = int(np.argmax(f1[:-1]))
    return float(thr[k]), float(f1[k])


def permutation_importance_table(fitted_pipeline, X_val, y_val, n_repeats: int = 5,
                                 scoring: str = "roc_auc", max_rows: int = 5000) -> pd.DataFrame:
    """Permutation importance of the *raw input columns* on held-out validation rows."""
    from sklearn.inspection import permutation_importance

    if len(X_val) > max_rows:
        idx = np.random.default_rng(config.SEED).choice(len(X_val), max_rows, replace=False)
        X_val, y_val = X_val.iloc[idx], np.asarray(y_val)[idx]
    r = permutation_importance(fitted_pipeline, X_val, y_val, n_repeats=n_repeats,
                               scoring=scoring, random_state=config.SEED, n_jobs=1)
    return (pd.DataFrame({"feature": X_val.columns, "importance": r.importances_mean,
                          "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def plot_importance(table: pd.DataFrame, top: int = 20, save_as: str | None = None,
                    title: str = "Permutation importance"):
    import matplotlib.pyplot as plt

    t = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(t) + 1.4))
    ax.barh(t["feature"], t["importance"], xerr=t["std"], color="#4C72B0", capsize=2)
    ax.set_xlabel("mức giảm điểm khi xáo trộn cột")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    if save_as:
        fig.savefig(config.FIG_DIR / save_as, dpi=150, bbox_inches="tight")
    return fig


def inject_missing(X: pd.DataFrame, cols, frac: float = 0.2, seed: int = config.SEED) -> pd.DataFrame:
    """Copy of ``X`` where ``frac`` of the values of ``cols`` are set to NaN completely at random.

    Used only for the simulated-missingness imputation study (clearly labelled as simulated).
    """
    rng = np.random.default_rng(seed)
    X = X.copy()
    for c in cols:
        mask = rng.random(len(X)) < frac
        col = X[c].astype(float) if pd.api.types.is_numeric_dtype(X[c]) else X[c].astype(object)
        X[c] = col.where(~mask, np.nan)
    return X


def export_feature_matrix(fitted_preprocessor, X_train, X_test, y_train=None, y_test=None,
                          prefix: str = "tabular_hotel", names: list[str] | None = None) -> dict:
    """Save the model-ready matrices to ``features/`` as ``.npy`` (float32) + feature names.

    ``fitted_preprocessor`` is the fitted pipeline without its final estimator
    (``pipeline[:-1]``), so the test matrix is transformed with train statistics only.
    """
    Xtr = np.asarray(fitted_preprocessor.transform(X_train), dtype=np.float32)
    Xte = np.asarray(fitted_preprocessor.transform(X_test), dtype=np.float32)
    paths = {"train_X": utils.save_npy(Xtr, f"{prefix}_train_X", dtype="float32"),
             "test_X": utils.save_npy(Xte, f"{prefix}_test_X", dtype="float32")}
    if y_train is not None:
        paths["train_y"] = utils.save_npy(np.asarray(y_train), f"{prefix}_train_y", dtype="int8")
    if y_test is not None:
        paths["test_y"] = utils.save_npy(np.asarray(y_test), f"{prefix}_test_y", dtype="int8")
    if names is None:
        try:
            names = [str(n) for n in fitted_preprocessor.named_steps["prep"].get_feature_names_out()]
            if len(names) != Xtr.shape[1]:
                names = [f"pc{i + 1}" for i in range(Xtr.shape[1])]
        except Exception:
            names = [f"f{i}" for i in range(Xtr.shape[1])]
    names_path = config.FEATURES_DIR / f"{prefix}_feature_names.json"
    names_path.write_text(json.dumps(names, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {utils.rel(names_path)} ({len(names)} names)")
    paths["feature_names"] = names_path
    return paths
