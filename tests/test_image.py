import numpy as np
import pandas as pd
import pytest

from modules import data, eda
from modules import image_features as imf
from modules import image_models as imm


@pytest.fixture()
def fake_images(tmp_path):
    """Tiny EuroSAT-like folder: 3 classes x 8 JPEGs of 64x64, class = dominant colour."""
    from PIL import Image

    rng = np.random.default_rng(0)
    root = tmp_path / "eurosat" / "2750"
    for k, name in enumerate(["AnnualCrop", "Forest", "SeaLake"]):
        (root / name).mkdir(parents=True)
        for i in range(8):
            arr = rng.integers(0, 60, (64, 64, 3), dtype=np.uint8)
            arr[..., k] += 150
            Image.fromarray(arr).save(root / name / f"{name}_{i}.jpg", quality=95)
    return root


def test_index_and_loading(fake_images):
    assert data._find_class_root(fake_images.parent) == fake_images
    idx = data.eurosat_index(fake_images)
    assert list(idx.columns) == ["path", "label", "label_id"] and len(idx) == 24
    assert idx["label_id"].tolist() == sorted(idx["label_id"].tolist())
    imgs = imf.load_images(idx["path"], progress=False)
    assert imgs.shape == (24, 64, 64, 3) and imgs.dtype == np.uint8
    assert imf.load_images(idx["path"][:2], size=32, progress=False).shape == (2, 32, 32, 3)
    stats = eda.image_size_stats(idx["path"])
    assert stats.iloc[0][["width", "height", "channels"]].tolist() == [64, 64, 3]
    rgb = eda.mean_rgb_by_class(imgs, idx["label_id"], ["AnnualCrop", "Forest", "SeaLake"])
    assert rgb.loc[0, "R_mean"] > rgb.loc[0, "G_mean"] and rgb.loc[2, "B_mean"] > rgb.loc[2, "R_mean"]


def test_hog_color_features_shape_and_layout():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (5, 64, 64, 3), dtype=np.uint8)
    feats = imf.hog_color_features(images, lbp=True, progress=False)
    layout = imf.hog_color_layout((64, 64, 3), lbp=True)
    # 64x64, 8x8 cells -> 7x7 blocks x (2x2 cells x 9 orientations) = 1764
    assert layout["hog"] == slice(0, 1764) and layout["color"] == slice(1764, 1812)
    assert feats.shape == (5, 1822) and feats.dtype == np.float32 and np.isfinite(feats).all()
    np.testing.assert_allclose(feats[:, layout["color"]].reshape(5, 3, 16).sum(axis=2), 1.0, atol=1e-5)
    np.testing.assert_allclose(feats[:, layout["lbp"]].sum(axis=1), 1.0, atol=1e-5)
    assert imf.hog_color_features(images, color_bins=0, progress=False).shape == (5, 1764)
    assert imf.hog_color_features(images, color_bins=8, progress=False).shape == (5, 1764 + 24)
    small = imf.hog_color_features(images, {"pixels_per_cell": (16, 16)}, progress=False)
    assert small.shape[1] == 3 * 3 * 4 * 9 + 48


def test_colour_histogram_separates_colours():
    red = np.zeros((1, 64, 64, 3), dtype=np.uint8)
    red[..., 0] = 200
    blue = np.zeros((1, 64, 64, 3), dtype=np.uint8)
    blue[..., 2] = 200
    hr, hb = imf._hsv_hist(red, 16), imf._hsv_hist(blue, 16)
    assert hr[0, :16].argmax() != hb[0, :16].argmax()          # different hue bins


def test_classifiers_on_features(fake_images):
    from modules import evaluate

    idx = data.eurosat_index(fake_images)
    y = idx["label_id"].to_numpy()
    feats = imf.hog_color_features(imf.load_images(idx["path"], progress=False), progress=False)
    logger = evaluate.ResultsLogger("image_test", reset=True)
    for clf, params, pca in [("logreg", {}, None), ("linear_svm", {}, None), ("rbf_svm", {}, 0.95),
                             ("random_forest", {"n_estimators": 20}, None)]:
        best = imm.tune_on_val(clf, [params], feats, y, feats, y, logger=logger, experiment="I1",
                               feature="hog", pca=pca, verbose=False)
        assert best["metrics"]["accuracy"] == 1.0
        if pca:
            assert best["n_features"] < feats.shape[1] and best["params"]["pca"] == pca
    m, pred = imm.test_eval(best, feats, y, logger=logger, experiment="I1_test")
    assert m["accuracy"] == 1.0 and len(logger.to_frame()) == 5
    with pytest.raises(ValueError):
        imm.get_classifier("zzz")


def test_feature_name():
    assert imf.feature_name("resnet50.tv2_in1k") == "resnet50_tv2_in1k"
    assert imf.feature_name("resnet50.tv2_in1k", 64) == "resnet50_tv2_in1k_s64"


@pytest.mark.slow
def test_extract_deep_features_resnet18(fake_images):
    pytest.importorskip("timm")
    idx = data.eurosat_index(fake_images).iloc[[0, 1, 8, 16]]
    feats = imf.extract_deep_features(idx["path"], "resnet18.a1_in1k", input_size=64, batch_size=3,
                                      device="cpu", num_workers=0, progress=False)
    assert feats.shape == (4, 512) and feats.dtype == np.float32 and np.isfinite(feats).all()
    model, cfg = imf.build_backbone("resnet18.a1_in1k", input_size=96, pretrained=False)
    assert cfg["input_size"] == (3, 96, 96) and cfg["crop_pct"] == 1.0


@pytest.mark.slow
def test_finetune_and_predict_cnn(fake_images):
    pytest.importorskip("timm")
    idx = data.eurosat_index(fake_images)
    train_df = idx.iloc[::2].reset_index(drop=True)
    val_df = idx.iloc[1::2].reset_index(drop=True)
    model, hist = imm.finetune_cnn("resnet18.a1_in1k", train_df, val_df,
                                   {"epochs": 1, "input_size": 64, "batch_size": 4},
                                   verbose=False)
    assert isinstance(hist, pd.DataFrame) and len(hist) == 1
    pred, proba = imm.predict_cnn(model, val_df, tta=True)
    assert pred.shape == (12,) and proba.shape == (12, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-4)


def test_gpu_augment_keeps_shape_range_and_content():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(16, 3, 64, 64, generator=gen)
    out = imm.gpu_augment(x.clone(), 96, gen)
    assert out.shape == (16, 3, 96, 96) and out.min() >= 0 and out.max() <= 1
    # a constant-colour tile stays (almost) the same colour: only the light jitter changes it
    flat = torch.full((8, 3, 64, 64), 0.5)
    aug = imm.gpu_augment(flat.clone(), 64, gen)
    assert (aug - 0.5).abs().max() < 0.2 and aug.std(dim=(2, 3)).max() < 1e-4
    # the up-sampling path without augmentation is a plain resize
    assert imm._resize_only(x, 128).shape == (16, 3, 128, 128)
