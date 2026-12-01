"""Task 3 - classifiers on image features and end-to-end CNN fine-tuning."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config, utils
from .evaluate import evaluate
from .image_features import build_backbone, load_images
from .text_models import expand_grid


# --------------------------------------------------------------------------- #
# Classical classifiers on pre-computed features
# --------------------------------------------------------------------------- #
def get_classifier(name: str, params: dict | None = None):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC, LinearSVC

    p = dict(params or {})
    seed = config.SEED
    if name == "logreg":
        return LogisticRegression(**{"C": 1.0, "max_iter": 500, "random_state": seed, **p})
    if name == "linear_svm":
        return LinearSVC(**{"C": 0.01, "dual": False, "max_iter": 3000, "random_state": seed, **p})
    if name == "rbf_svm":
        return SVC(**{"kernel": "rbf", "C": 10.0, "gamma": "scale", "cache_size": 1000,
                      "random_state": seed, **p})
    if name == "random_forest":
        return RandomForestClassifier(**{"n_estimators": 300, "n_jobs": config.N_JOBS,
                                         "random_state": seed, **p})
    raise ValueError(f"Unknown classifier: {name}")


def make_model(name: str, params: dict | None = None, scale: bool = True, pca: float | None = None):
    """``StandardScaler`` -> optional ``PCA`` -> classifier, as one sklearn pipeline.

    Scaler and PCA are fitted on the training features only. Random forests do
    not need scaling, so ``scale`` is ignored for them unless PCA is requested.
    """
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps = []
    if (scale and name != "random_forest") or pca:
        steps.append(("scaler", StandardScaler()))
    if pca:
        steps.append(("pca", PCA(n_components=pca, svd_solver="full", random_state=config.SEED)))
    steps.append(("model", get_classifier(name, params)))
    return Pipeline(steps)


def fit_eval(name: str, params: dict, X_train, y_train, X_eval, y_eval, scale: bool = True,
             pca: float | None = None):
    """Fit one classifier, evaluate it; returns ``(model, metrics incl. timings, y_pred)``."""
    model = make_model(name, params, scale=scale, pca=pca)
    with utils.timer() as t_fit:
        model.fit(X_train, y_train)
    with utils.timer() as t_pred:
        y_pred = model.predict(X_eval)
    metrics = evaluate(y_eval, y_pred)
    metrics.update(fit_time_s=t_fit.seconds, predict_time_s=t_pred.seconds)
    return model, metrics, y_pred


def tune_on_val(name: str, grid, X_train, y_train, X_val, y_val, logger=None,
                experiment: str = "", feature: str = "", scale: bool = True,
                pca: float | None = None, metric: str = "f1_macro", verbose: bool = True) -> dict:
    """Grid search scored on the validation split; every candidate is logged (``split="val"``).

    Returns the best fitted ``model`` (trained on the train split only), its
    ``params``, ``metrics`` and the ``table`` of all candidates.
    """
    best, rows = None, []
    for params in expand_grid(grid):
        model, m, _ = fit_eval(name, params, X_train, y_train, X_val, y_val, scale=scale, pca=pca)
        n_inputs = int(X_train.shape[1])
        if pca:
            n_inputs = int(model.named_steps["pca"].n_components_)
        logged = {**params, **({"pca": pca} if pca else {})}
        if logger is not None:
            logger.log(experiment=experiment, feature=feature, model=name, params=logged,
                       metrics=m, fit_time=m["fit_time_s"], predict_time=m["predict_time_s"],
                       split="val", n_features=n_inputs, n_train=int(X_train.shape[0]))
        rows.append({"feature": feature, "model": name, "params": logged, **m, "n_features": n_inputs,
                     "n_train": int(X_train.shape[0])})
        if verbose:
            print(f"  {feature:<34} {name:<14} {str(logged):<30} val acc={m['accuracy']:.4f} "
                  f"f1={m['f1_macro']:.4f} fit={m['fit_time_s']:.1f}s")
        if best is None or m[metric] > best["metrics"][metric]:
            best = {"model": model, "params": logged, "metrics": m, "n_features": n_inputs,
                    "n_train": int(X_train.shape[0])}
        else:
            del model
    best.update(name=name, feature=feature, table=pd.DataFrame(rows))
    return best


def test_eval(best: dict, X_test, y_test, logger=None, experiment: str = "") -> tuple[dict, np.ndarray]:
    """Evaluate an already-selected model once on the test split and log it."""
    with utils.timer() as t:
        y_pred = best["model"].predict(X_test)
    m = evaluate(y_test, y_pred)
    if logger is not None:
        logger.log(experiment=experiment, feature=best["feature"], model=best["name"],
                   params=best["params"], metrics=m,
                   fit_time=best["metrics"].get("fit_time_s", np.nan), predict_time=t.seconds,
                   split="test", n_features=best.get("n_features"), n_train=best.get("n_train"))
    return m, y_pred


# --------------------------------------------------------------------------- #
# End-to-end fine-tuning (deep-learning extension)
# --------------------------------------------------------------------------- #
DEFAULT_FT_CFG = {
    "input_size": 224,
    "epochs": 8,
    "batch_size": 64,
    "lr_head": 2e-4,
    "lr_backbone": 5e-5,
    "weight_decay": 0.05,
    "warmup_epochs": 1,
    "label_smoothing": 0.1,
    "drop_path_rate": 0.1,
    "augment": True,
    "seed": config.SEED,
}


def _to_device_tensor(images: np.ndarray, device: str):
    """uint8 ``(N, H, W, 3)`` numpy -> uint8 ``(N, 3, H, W)`` tensor on ``device``."""
    import torch

    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous().to(device)


def gpu_augment(x, size: int, generator=None):
    """Batched, per-sample augmentation of square tiles, done on the tensor's device.

    ``x``: float ``(B, 3, H, W)`` in [0, 1]. Each sample independently gets
    * a random horizontal flip, vertical flip and rotation by a multiple of 90
      degrees (satellite tiles have no canonical orientation),
    * a light random-resized-crop (area 75-100 %, aspect ratio 0.9-1.1),
    * light colour jitter (brightness / contrast / saturation in [0.9, 1.1]).
    The geometric part is one affine ``grid_sample`` that also up-samples the
    tile to ``size`` x ``size`` (bicubic), so no CPU data-loading work is needed.
    """
    import torch
    import torch.nn.functional as F

    b, dev = x.shape[0], x.device

    def rand(*shape):
        return torch.rand(*shape, generator=generator, device=dev)

    # crop window (fractions of the full tile) and its centre in [-1, 1] coordinates
    area = 0.75 + 0.25 * rand(b)
    ratio = torch.exp((rand(b) * 2 - 1) * math.log(1.1))
    w = torch.sqrt(area * ratio).clamp(max=1.0)
    h = torch.sqrt(area / ratio).clamp(max=1.0)
    cx = (rand(b) * 2 - 1) * (1 - w)
    cy = (rand(b) * 2 - 1) * (1 - h)
    # flips = sign changes, rot90 = swapping the roles of x and y
    sx = torch.where(rand(b) < 0.5, -1.0, 1.0)
    sy = torch.where(rand(b) < 0.5, -1.0, 1.0)
    swap = rand(b) < 0.5
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = torch.where(swap, 0.0, w * sx)
    theta[:, 0, 1] = torch.where(swap, w * sx, 0.0)
    theta[:, 1, 0] = torch.where(swap, h * sy, 0.0)
    theta[:, 1, 1] = torch.where(swap, 0.0, h * sy)
    theta[:, 0, 2], theta[:, 1, 2] = cx, cy
    grid = F.affine_grid(theta, (b, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bicubic", padding_mode="reflection", align_corners=False)

    def factor():
        return (0.9 + 0.2 * rand(b)).view(b, 1, 1, 1)

    def luma(t):
        return 0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3]

    x = x * factor()                                    # brightness
    mean = luma(x).mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * factor() + mean                    # contrast
    gray = luma(x)
    x = gray + (x - gray) * factor()                    # saturation
    return x.clamp_(0, 1)


def _resize_only(x, size: int):
    """float ``(B, 3, H, W)`` in [0, 1] -> bicubic up-sampling to ``size`` (evaluation path)."""
    import torch.nn.functional as F

    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp_(0, 1)
    return x


def _normalize(x, mean, std):
    import torch

    mean = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def _labels_of(df: pd.DataFrame) -> np.ndarray:
    return df["label_id"].to_numpy(dtype=np.int64)


def finetune_cnn(backbone_name: str, train_df: pd.DataFrame, val_df: pd.DataFrame,
                 cfg: dict | None = None, verbose: bool = True):
    """Fine-tune an ImageNet-pretrained ``timm`` model end-to-end on image tiles.

    Plain PyTorch loop: AdamW with a smaller learning rate for the backbone than
    for the new head, linear warm-up then cosine decay, label smoothing, mixed
    precision, and flip / rot90 / random-resized-crop / colour-jitter
    augmentation applied per sample on the GPU (:func:`gpu_augment`). The tiles
    are tiny, so the whole training set lives on the device as one uint8 tensor.
    The weights with the best validation macro-F1 are saved to ``results/cache``
    and restored at the end. ``train_df`` / ``val_df`` need the columns ``path``
    and ``label_id``. Returns ``(model, history)``; ``history`` is a DataFrame
    with one row per epoch.
    """
    import torch

    cfg = {**DEFAULT_FT_CFG, **(cfg or {})}
    utils.set_seed(cfg["seed"])
    device = config.get_device()
    use_amp = device == "cuda"
    y_tr_np, y_va_np = _labels_of(train_df), _labels_of(val_df)
    n_classes = int(max(y_tr_np.max(), y_va_np.max())) + 1

    try:
        model, data_cfg = build_backbone(backbone_name, input_size=cfg["input_size"],
                                         num_classes=n_classes, drop_path_rate=cfg["drop_path_rate"])
    except TypeError:               # architecture without stochastic depth
        model, data_cfg = build_backbone(backbone_name, input_size=cfg["input_size"],
                                         num_classes=n_classes)
    size, mean, std = data_cfg["input_size"][-1], data_cfg["mean"], data_cfg["std"]
    model = model.to(device)
    if use_amp:
        model = model.to(memory_format=torch.channels_last)

    x_tr = _to_device_tensor(load_images(train_df["path"], progress=False), device)
    x_va = _to_device_tensor(load_images(val_df["path"], progress=False), device)
    y_tr = torch.from_numpy(y_tr_np).to(device)
    y_va = torch.from_numpy(y_va_np).to(device)
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    bs = cfg["batch_size"]
    steps_per_epoch = max(1, len(x_tr) // bs)          # the last incomplete batch is dropped

    head_ids = {id(p) for p in model.get_classifier().parameters()}
    groups = {"head_decay": [], "head_no_decay": [], "body_decay": [], "body_no_decay": []}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        key = ("head" if id(p) in head_ids else "body") + ("_no_decay" if p.ndim <= 1 else "_decay")
        groups[key].append(p)
    opt = torch.optim.AdamW([
        {"params": groups["head_decay"], "lr": cfg["lr_head"], "weight_decay": cfg["weight_decay"]},
        {"params": groups["head_no_decay"], "lr": cfg["lr_head"], "weight_decay": 0.0},
        {"params": groups["body_decay"], "lr": cfg["lr_backbone"], "weight_decay": cfg["weight_decay"]},
        {"params": groups["body_no_decay"], "lr": cfg["lr_backbone"], "weight_decay": 0.0},
    ])
    total = steps_per_epoch * cfg["epochs"]
    warmup = max(1, int(steps_per_epoch * cfg["warmup_epochs"]))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    eval_loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    ckpt = config.CACHE_DIR / f"ft_{backbone_name.replace('.', '_').replace('/', '_')}.pt"

    def prepare(xb, train: bool):
        xb = xb.float().div_(255.0)
        xb = gpu_augment(xb, size, gen) if (train and cfg["augment"]) else _resize_only(xb, size)
        xb = _normalize(xb, mean, std)
        return xb.contiguous(memory_format=torch.channels_last) if use_amp else xb

    history, best_f1 = [], -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        with utils.timer() as t_epoch:
            model.train()
            perm = torch.randperm(len(x_tr), generator=gen, device=device)
            run_loss = torch.zeros((), device=device)
            for i in range(steps_per_epoch):
                idx = perm[i * bs:(i + 1) * bs]
                xb, yb = prepare(x_tr[idx], True), y_tr[idx]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = loss_fn(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                run_loss += loss.detach()
            model.eval()
            val_loss, preds = 0.0, []
            with torch.inference_mode():
                for i in range(0, len(x_va), bs * 2):
                    xb, yb = prepare(x_va[i:i + bs * 2], False), y_va[i:i + bs * 2]
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                        logits = model(xb).float()
                    val_loss += eval_loss_fn(logits, yb).item()
                    preds.append(logits.argmax(1))
        m = evaluate(y_va_np, torch.cat(preds).cpu().numpy())
        row = {"epoch": epoch, "train_loss": run_loss.item() / steps_per_epoch,
               "val_loss": val_loss / len(x_va), "val_accuracy": m["accuracy"],
               "val_f1_macro": m["f1_macro"], "lr_head": opt.param_groups[0]["lr"],
               "epoch_time_s": t_epoch.seconds}
        history.append(row)
        if verbose:
            print(f"epoch {epoch:>2}/{cfg['epochs']} train_loss={row['train_loss']:.4f} "
                  f"val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.4f} "
                  f"val_f1={row['val_f1_macro']:.4f} ({t_epoch.seconds:.0f}s)")
        if m["f1_macro"] > best_f1:
            best_f1 = m["f1_macro"]
            torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    del x_tr, x_va
    model.ft_info_ = {"backbone": backbone_name, "input_size": size, "mean": mean, "std": std,
                      "best_val_f1": best_f1, "checkpoint": utils.rel(ckpt)}
    history = pd.DataFrame(history)
    history.attrs.update(train_time_s=float(history["epoch_time_s"].sum()), best_val_f1=best_f1,
                         backbone=backbone_name, cfg=cfg)
    return model, history


def predict_cnn(model, df_or_paths, tta: bool = True, batch_size: int = 256,
                device: str | None = None):
    """Predict with a fine-tuned model. With ``tta`` the softmax outputs of the image and its
    horizontal / vertical flips are averaged. Returns ``(y_pred, probabilities)``."""
    import torch

    info = model.ft_info_
    device = device or config.get_device()
    use_amp = device == "cuda"
    paths = df_or_paths["path"] if isinstance(df_or_paths, pd.DataFrame) else df_or_paths
    x_all = _to_device_tensor(load_images(paths, progress=False), device)
    model = model.to(device).eval()
    probs = []
    with torch.inference_mode():
        for start in range(0, len(x_all), batch_size):
            xb = x_all[start:start + batch_size].float().div_(255.0)
            xb = _normalize(_resize_only(xb, info["input_size"]), info["mean"], info["std"])
            if use_amp:
                xb = xb.contiguous(memory_format=torch.channels_last)
            views = [xb, xb.flip(-1), xb.flip(-2)] if tta else [xb]
            p = 0
            for v in views:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    p = p + torch.softmax(model(v).float(), dim=1)
            probs.append((p / len(views)).cpu().numpy())
    probs = np.concatenate(probs).astype(np.float32)
    return probs.argmax(axis=1), probs
