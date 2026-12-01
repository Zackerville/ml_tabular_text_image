"""Task 2 - classifiers for text features and end-to-end Transformer fine-tuning."""
from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from . import config, utils
from .evaluate import evaluate


# --------------------------------------------------------------------------- #
# Classifiers
# --------------------------------------------------------------------------- #
class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Small multi-class MLP head for dense embeddings (PyTorch, GPU when available).

    ``Linear -> ReLU -> Dropout`` blocks, AdamW with a one-cycle schedule and
    early stopping on a stratified hold-out taken from the training data
    (``val_fraction``), so the caller's validation / test sets stay untouched.
    Follows the scikit-learn estimator interface (``fit`` / ``predict`` /
    ``predict_proba``) and can be used inside a ``Pipeline``.

    scikit-learn's ``MLPClassifier`` does the same job on CPU only; on the
    2-vCPU Colab machine it needs several minutes per 768-d embedding set,
    whereas this version takes seconds on the GPU.
    """

    def __init__(self, hidden=(512,), dropout=0.2, lr=1e-3, weight_decay=1e-4, batch_size=256,
                 max_epochs=30, patience=4, val_fraction=0.1, random_state=config.SEED,
                 device=None, verbose=0):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state
        self.device = device
        self.verbose = verbose

    def fit(self, X, y):
        import copy

        import torch
        import torch.nn as nn
        from sklearn.model_selection import train_test_split

        X = np.asarray(X, dtype=np.float32)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        self.n_features_in_ = X.shape[1]
        device = self.device or config.get_device()
        torch.manual_seed(self.random_state)

        tr, va = train_test_split(np.arange(len(y_idx)), test_size=self.val_fraction, stratify=y_idx,
                                  random_state=self.random_state)
        Xt, yt = torch.from_numpy(X[tr]).to(device), torch.from_numpy(y_idx[tr]).long().to(device)
        Xv, yv = torch.from_numpy(X[va]).to(device), torch.from_numpy(y_idx[va]).long().to(device)

        layers, d = [], X.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(self.dropout)]
            d = h
        layers.append(nn.Linear(d, len(self.classes_)))
        model = nn.Sequential(*layers).to(device)
        loss_fn = nn.CrossEntropyLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = max(1, int(np.ceil(len(tr) / self.batch_size)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr,
                                                    total_steps=steps * self.max_epochs)
        gen = torch.Generator(device=device).manual_seed(self.random_state)

        best_acc, best_state, bad = -1.0, None, 0
        self.history_ = []
        for epoch in range(1, self.max_epochs + 1):
            model.train()
            perm = torch.randperm(len(tr), generator=gen, device=device)
            total = torch.zeros((), device=device)
            for i in range(steps):
                idx = perm[i * self.batch_size:(i + 1) * self.batch_size]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                sched.step()
                total += loss.detach() * len(idx)
            model.eval()
            with torch.no_grad():
                logits = model(Xv)
                val_loss = loss_fn(logits, yv).item()
                val_acc = (logits.argmax(1) == yv).float().mean().item()
            self.history_.append({"epoch": epoch, "train_loss": total.item() / len(tr),
                                  "val_loss": val_loss, "val_accuracy": val_acc})
            if self.verbose:
                print(f"epoch {epoch:3d} train_loss={total.item() / len(tr):.4f} "
                      f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            if val_acc > best_acc + 1e-5:
                best_acc, bad = val_acc, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        self.model_, self.device_ = model.eval(), device
        self.n_iter_, self.best_val_accuracy_ = len(self.history_), float(best_acc)
        return self

    def predict_proba(self, X):
        import torch

        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 16384):
                logits = self.model_(X[i:i + 16384].to(self.device_))
                out.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes_)), dtype=np.float32)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def get_classifier(name: str, params: dict | None = None):
    """Classifier factory for sparse or dense text features.

    ``multinomial_nb`` only accepts non-negative features (BoW / TF-IDF).
    ``mlp`` is the PyTorch head (:class:`TorchMLPClassifier`, GPU when available);
    ``sklearn_mlp`` is scikit-learn's CPU-only ``MLPClassifier`` with early stopping.
    """
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import LinearSVC

    p = dict(params or {})
    seed = config.SEED
    if name == "multinomial_nb":
        return MultinomialNB(**{"alpha": 0.1, **p})
    if name == "logreg":
        return LogisticRegression(**{"C": 1.0, "solver": "saga", "max_iter": 200, "tol": 1e-3,
                                     "random_state": seed, **p})
    if name == "linear_svm":
        return LinearSVC(**{"C": 0.5, "dual": "auto", "max_iter": 3000, "random_state": seed, **p})
    if name == "sgd":
        return SGDClassifier(**{"loss": "modified_huber", "alpha": 1e-5, "max_iter": 50,
                                "tol": 1e-4, "n_jobs": config.N_JOBS, "random_state": seed, **p})
    if name == "mlp":
        return TorchMLPClassifier(**p)
    if name == "sklearn_mlp":
        return MLPClassifier(**{"hidden_layer_sizes": (512,), "batch_size": 256,
                                "learning_rate_init": 1e-3, "alpha": 1e-4, "max_iter": 40,
                                "early_stopping": True, "validation_fraction": 0.1,
                                "n_iter_no_change": 4, "random_state": seed, **p})
    raise ValueError(f"Unknown classifier: {name}")


def make_model(name: str, params: dict | None = None, scale: bool = False):
    """Classifier, optionally preceded by a ``StandardScaler`` (for dense embeddings)."""
    clf = get_classifier(name, params)
    if not scale:
        return clf
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), clf)


def expand_grid(grid: dict | list | None) -> list[dict]:
    """``{"C": [1, 4]}`` -> ``[{"C": 1}, {"C": 4}]``; a list of dicts is returned unchanged."""
    if not grid:
        return [{}]
    if isinstance(grid, list):
        return grid
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def fit_eval(name: str, params: dict, X_train, y_train, X_eval, y_eval, scale: bool = False):
    """Fit one classifier and evaluate it; returns ``(model, metrics, y_pred)``.

    ``metrics`` also carries ``fit_time_s`` and ``predict_time_s``.
    """
    model = make_model(name, params, scale=scale)
    with utils.timer() as t_fit:
        model.fit(X_train, y_train)
    with utils.timer() as t_pred:
        y_pred = model.predict(X_eval)
    metrics = evaluate(y_eval, y_pred)
    metrics.update(fit_time_s=t_fit.seconds, predict_time_s=t_pred.seconds)
    return model, metrics, y_pred


def tune_on_val(name: str, grid, X_train, y_train, X_val, y_val, logger=None,
                experiment: str = "", feature: str = "", scale: bool = False,
                metric: str = "f1_macro", verbose: bool = True) -> dict:
    """Small grid search scored on the validation split (cheaper than CV on 100k+ documents).

    Every candidate is logged with ``split="val"``. Returns a dict with the best
    fitted ``model`` (trained on the train split only), ``params``, ``metrics``
    and the full ``table``. The test set is never touched here.
    """
    best, rows = None, []
    for params in expand_grid(grid):
        model, m, _ = fit_eval(name, params, X_train, y_train, X_val, y_val, scale=scale)
        if logger is not None:
            logger.log(experiment=experiment, feature=feature, model=name, params=params,
                       metrics=m, fit_time=m["fit_time_s"], predict_time=m["predict_time_s"],
                       split="val", n_features=int(X_train.shape[1]), n_train=int(X_train.shape[0]))
        rows.append({"feature": feature, "model": name, "params": params, **m})
        if verbose:
            print(f"  {feature:<28} {name:<15} {str(params):<34} val acc={m['accuracy']:.4f} "
                  f"f1={m['f1_macro']:.4f} fit={m['fit_time_s']:.1f}s")
        if best is None or m[metric] > best["metrics"][metric]:
            best = {"model": model, "params": params, "metrics": m, "n_train": int(X_train.shape[0])}
        else:
            del model
    best.update(name=name, feature=feature, scale=scale, table=pd.DataFrame(rows))
    return best


def test_eval(best: dict, X_test, y_test, logger=None, experiment: str = "") -> tuple[dict, np.ndarray]:
    """Evaluate an already-selected model once on the test split and log it."""
    with utils.timer() as t:
        y_pred = best["model"].predict(X_test)
    m = evaluate(y_test, y_pred)
    if logger is not None:
        logger.log(experiment=experiment, feature=best["feature"], model=best["name"],
                   params=best["params"], metrics=m, fit_time=best["metrics"].get("fit_time_s", np.nan),
                   predict_time=t.seconds, split="test", n_features=int(X_test.shape[1]),
                   n_train=best.get("n_train"))
    return m, y_pred


# --------------------------------------------------------------------------- #
# End-to-end fine-tuning (deep-learning extension)
# --------------------------------------------------------------------------- #
DEFAULT_FT_CFG = {
    "epochs": 2,
    "lr": 2e-5,
    "batch_size": 32,
    "eval_batch_size": 128,
    "warmup_ratio": 0.06,
    "weight_decay": 0.01,
    "max_len": 128,
    "evals_per_epoch": 2,       # validation + checkpoint this many times per epoch
    "logging_steps": 100,
    "output_dir": None,         # default: results/cache/ft_<model> (never committed)
    "seed": config.SEED,
}


class _EncodedDataset:
    """Minimal map-style dataset over pre-tokenised texts (no dependency on ``datasets``)."""

    def __init__(self, encodings: dict, labels=None):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = None if labels is None else [int(v) for v in labels]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i):
        item = {"input_ids": self.input_ids[i], "attention_mask": self.attention_mask[i]}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


def _compute_metrics(eval_pred):
    logits, labels = eval_pred[0], eval_pred[1]
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    m = evaluate(labels, np.argmax(logits, axis=-1))
    return {k: m[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")}


def finetune_transformer(model_name: str, train_texts, train_y, val_texts, val_y,
                         cfg: dict | None = None):
    """Fine-tune a pretrained Transformer for sequence classification with HF ``Trainer``.

    Dynamic padding, mixed precision on GPU, linear schedule with warm-up; the
    checkpoint with the best validation macro-F1 is restored at the end.
    Returns ``(model, history)`` where ``history`` is a DataFrame with the
    logged training loss and the validation metrics.
    """
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    cfg = {**DEFAULT_FT_CFG, **(cfg or {})}
    utils.set_seed(cfg["seed"])
    train_texts, val_texts = list(train_texts), list(val_texts)
    num_labels = int(max(np.max(train_y), np.max(val_y))) + 1

    tok = AutoTokenizer.from_pretrained(model_name)
    enc_tr = tok(train_texts, truncation=True, max_length=cfg["max_len"])
    enc_va = tok(val_texts, truncation=True, max_length=cfg["max_len"])
    ds_tr, ds_va = _EncodedDataset(enc_tr, train_y), _EncodedDataset(enc_va, val_y)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    steps_per_epoch = math.ceil(len(ds_tr) / cfg["batch_size"])
    total_steps = steps_per_epoch * cfg["epochs"]
    eval_steps = max(1, steps_per_epoch // max(1, cfg["evals_per_epoch"]))
    out_dir = cfg["output_dir"] or str(config.CACHE_DIR / f"ft_{model_name.replace('/', '_')}")
    use_cuda = torch.cuda.is_available()

    wanted = dict(
        output_dir=out_dir,
        num_train_epochs=cfg["epochs"],
        learning_rate=cfg["lr"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["eval_batch_size"],
        weight_decay=cfg["weight_decay"],
        warmup_steps=int(cfg["warmup_ratio"] * total_steps),
        lr_scheduler_type="linear",
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_strategy="steps",
        logging_steps=min(cfg["logging_steps"], eval_steps),
        fp16=use_cuda,
        report_to="none",
        seed=cfg["seed"],
        dataloader_num_workers=0,
    )
    # keep only the arguments known to the installed transformers version
    fields = {f.name for f in dataclasses.fields(TrainingArguments)}
    if "eval_strategy" not in fields and "evaluation_strategy" in fields:   # transformers < 4.41
        wanted["evaluation_strategy"] = wanted.pop("eval_strategy")
    kwargs = {k: v for k, v in wanted.items() if k in fields}
    try:
        args = TrainingArguments(**kwargs)
    except ValueError:      # some versions reject save_only_model together with load_best_model_at_end
        kwargs.pop("save_only_model", None)
        args = TrainingArguments(**kwargs)

    trainer = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=_compute_metrics)
    with utils.timer() as t:
        trainer.train()
    history = history_frame(trainer.state.log_history)
    history.attrs.update(train_time_s=t.seconds, model_name=model_name, cfg=cfg,
                         best_metric=trainer.state.best_metric,
                         steps_per_epoch=steps_per_epoch)
    model = trainer.model.eval()
    return model, history


def history_frame(log_history: list[dict]) -> pd.DataFrame:
    """Merge the Trainer log (train loss rows + eval rows) into one row per step."""
    rows: dict[int, dict] = {}
    for rec in log_history:
        step = rec.get("step")
        if step is None:
            continue
        row = rows.setdefault(step, {"step": step, "epoch": rec.get("epoch")})
        if "loss" in rec:
            row["train_loss"] = rec["loss"]
            row["lr"] = rec.get("learning_rate")
        for k, v in rec.items():
            if k.startswith("eval_") and k in ("eval_loss", "eval_accuracy", "eval_f1_macro",
                                               "eval_precision_macro", "eval_recall_macro"):
                row[k.replace("eval_", "val_")] = v
    return pd.DataFrame([rows[k] for k in sorted(rows)])


def predict_transformer(model, texts, model_name: str, max_len: int = 128, batch_size: int = 128,
                        device: str | None = None, progress: bool = True):
    """Predict with a fine-tuned model. Returns ``(y_pred, probabilities)`` in the input order."""
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer

    device = device or config.get_device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = model.to(device).eval()
    texts = list(texts)
    order = np.argsort([len(t) for t in texts])[::-1]
    probs = None
    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), batch_size), desc="predict", disable=not progress,
                          leave=False):
            idx = order[start:start + batch_size]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**enc).logits
            p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            if probs is None:
                probs = np.zeros((len(texts), p.shape[1]), dtype=np.float32)
            probs[idx] = p
    return probs.argmax(axis=1), probs
