"""Unit tests (CPU, synthetic data, seconds). Run: python -m pytest tests/test_core.py -q"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from c2ieval import metrics as M  # noqa: E402
from c2ieval.preprocess import load_preprocessed, preprocess_image  # noqa: E402

PP = {"size": 224, "center_crop": True, "resample": "bicubic", "alpha_background": [255, 255, 255]}
CPU = torch.device("cpu")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- preprocessing

@pytest.mark.parametrize("mode,size", [("L", (500, 375)), ("L", (375, 500)), ("CMYK", (640, 480)), ("RGBA", (512, 512)),
                                       ("P", (300, 200)), ("RGB", (512, 512)), ("RGB", (224, 224)), ("I;16", (100, 300)),
                                       ("LA", (256, 128))])
def test_preprocess_modes_and_sizes(tmp_path, mode, size):
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).convert(mode)
    out = preprocess_image(img, PP)
    assert out.mode == "RGB" and out.size == (224, 224)
    p = tmp_path / ("x.png" if mode != "CMYK" else "x.jpg")
    img.save(p)
    arr = load_preprocessed(str(p), PP)
    assert arr.shape == (224, 224, 3) and arr.dtype == np.uint8


def test_grayscale_channels_equal():
    g = Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (300, 2))[:, :400], "L")
    a = np.asarray(preprocess_image(g, PP))
    assert (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all()


def test_center_crop_removes_sides():
    a = np.zeros((300, 500, 3), np.uint8)
    a[:, :100] = 255          # a white band only in the left 100 columns -> cropped away (crop = cols 100..400)
    out = np.asarray(preprocess_image(Image.fromarray(a), PP))
    assert out.max() == 0
    b = np.zeros((500, 300, 3), np.uint8)
    b[:100] = 255             # tall image: top 100 rows cropped away
    assert np.asarray(preprocess_image(Image.fromarray(b), PP)).max() == 0


def test_generated_512_is_plain_pil_bicubic():
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8))
    ref = np.asarray(img.resize((224, 224), Image.Resampling.BICUBIC))
    assert (np.asarray(preprocess_image(img, PP)) == ref).all()


def test_downscale_is_antialiased():
    # 1-pixel checkerboard: an antialiased downscale averages it to ~uniform grey; point sampling keeps it
    cb = ((np.indices((512, 512)).sum(0) % 2) * 255).astype(np.uint8)
    img = Image.fromarray(np.stack([cb] * 3, -1))
    aa = np.asarray(preprocess_image(img, PP)).astype(float)
    t = torch.tensor(cb, dtype=torch.float32)[None, None]
    naive = torch.nn.functional.interpolate(t, size=(224, 224), mode="bicubic", align_corners=False, antialias=False)
    assert aa.std() < 10 and naive.std().item() > 50


def test_alpha_composited_on_white():
    img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    assert np.asarray(preprocess_image(img, PP)).min() == 255


# ----------------------------------------------------------------------------- estimators

def _brute_u(K: np.ndarray) -> float:
    n = K.shape[0]
    return (K.sum() - np.trace(K)) / (n * (n - 1))


def test_cmmd_unbiased_and_official_vs_bruteforce():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(60, 16)), rng.normal(size=(200, 16)) + 0.3
    obj = M.CMMD(x, y, sigma=10.0, scale=1000.0, device=CPU)
    xn, yn = M.l2n(x), M.l2n(y)
    k = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / 200.0)  # noqa: E731
    u = 1000 * (_brute_u(k(xn, xn)) + _brute_u(k(yn, yn)) - 2 * k(xn, yn).mean())
    v = 1000 * (k(xn, xn).mean() + k(yn, yn).mean() - 2 * k(xn, yn).mean())
    assert obj.point("unbiased") == pytest.approx(u, rel=1e-9)
    assert obj.point_official() == pytest.approx(v, rel=1e-9)
    assert obj.point("official") == pytest.approx(v, rel=1e-9)


def test_cmmd_official_matches_reference_code():
    rng = np.random.default_rng(3)
    x, y = M.l2n(rng.normal(size=(80, 32))), M.l2n(rng.normal(size=(150, 32)) + 0.2)
    pt = _load(ROOT / "third_party/cmmd_pytorch/distance.py", "cmmd_pt_distance")
    ref_pt = float(pt.mmd(x.copy(), y.copy()))
    ours = M.CMMD(x, y, 10.0, 1000.0, CPU).point_official()
    assert ours == pytest.approx(ref_pt, rel=1e-9)
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    gr = _load(ROOT / "third_party/google_research_cmmd/distance.py", "cmmd_gr_distance")
    assert ours == pytest.approx(float(gr.mmd(x, y)), rel=1e-9)


@pytest.mark.parametrize("n,N,max_sub", [(40, 300, 1000), (40, 40, 1000), (50, 300, 20)])
def test_subset_kid_matches_cleanfid(n, N, max_sub):
    from cleanfid import fid as cfid
    rng = np.random.default_rng(5)
    x, y = np.abs(rng.normal(size=(n, 24))), np.abs(rng.normal(size=(N, 24))) * 1.1
    obj = M.SubsetPolyMMD(x, y, 3, None, 1.0, 100, max_sub, seed=7, scale=1.0, device=CPU)
    np.random.seed(7)
    ref = cfid.kernel_distance(x, y, num_subsets=100, max_subset_size=max_sub)
    assert obj.point() == pytest.approx(ref, rel=1e-9, abs=1e-12)


def test_fid_eig_matches_cleanfid():
    from cleanfid import fid as cfid
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(120, 30)), rng.normal(size=(400, 30)) * 1.2 + 0.1
    obj = M.FID(x, y, CPU)
    ref = cfid.frechet_distance(x.mean(0), np.cov(x, rowvar=False), y.mean(0), np.cov(y, rowvar=False))
    assert obj.point() == pytest.approx(ref, rel=1e-6)   # scipy sqrtm vs eigvalsh: ~1e-7 numerical noise
    assert obj.point_cleanfid() == pytest.approx(ref, rel=1e-12)


def test_fid_low_rank_eig_matches_cleanfid():
    # n < d (rank-deficient covariance), as with 500 images x 2048 features
    from cleanfid import fid as cfid
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(40, 64)), rng.normal(size=(500, 64))
    obj = M.FID(x, y, CPU)
    ref = cfid.frechet_distance(x.mean(0), np.cov(x, rowvar=False), y.mean(0), np.cov(y, rowvar=False))
    assert obj.point() == pytest.approx(ref, rel=1e-6)


def test_bootstrap_replicates_equal_explicit_resamples():
    rng = np.random.default_rng(9)
    x, y = rng.normal(size=(30, 8)), rng.normal(size=(100, 8))
    idx = M.bootstrap_idx(30, 5, seed=1)
    cm = M.CMMD(x, y, 10.0, 1000.0, CPU)
    fd = M.FID(x, y, CPU)
    reps_c, reps_f = cm.replicates(idx), fd.replicates(idx)
    from cleanfid import fid as cfid
    for b in range(5):
        ii = idx[b].numpy()
        xb = M.l2n(x)[ii]
        K = np.exp(-((xb[:, None] - xb[None]) ** 2).sum(-1) / 200.0)
        same = ii[:, None] == ii[None, :]
        kxx = K[~same].mean()                                   # pairs of distinct original images
        yn = M.l2n(y)
        kyy = np.exp(-((yn[:, None] - yn[None]) ** 2).sum(-1) / 200.0)
        kxy = np.exp(-((xb[:, None] - yn[None]) ** 2).sum(-1) / 200.0).mean()
        assert reps_c[b] == pytest.approx(1000 * (kxx + _brute_u(kyy) - 2 * kxy), rel=1e-9)
        xf = x[ii]
        ref = cfid.frechet_distance(xf.mean(0), np.cov(xf, rowvar=False), y.mean(0), np.cov(y, rowvar=False))
        assert reps_f[b] == pytest.approx(ref, rel=1e-6)


def test_self_consistency_near_zero():
    rng = np.random.default_rng(11)
    x = M.l2n(rng.normal(size=(200, 64)))
    cm = M.CMMD(x, x, 10.0, 1000.0, CPU)
    # unbiased MMD(X, X) = 2 (U - V) = -2 (1 - U) / n  (small negative, -> 0 as n grows)
    K = np.exp(-((x[:, None] - x[None]) ** 2).sum(-1) / 200.0)
    assert cm.point() == pytest.approx(-2000 * (1 - _brute_u(K)) / 200, rel=1e-9) and cm.point() < 0
    assert cm.point_official() == pytest.approx(0.0, abs=1e-9)  # V-statistic: exactly 0
    xi = np.abs(rng.normal(size=(200, 64)))
    kid = M.SubsetPolyMMD(xi, xi, 3, None, 1.0, 100, 1000, 0, 1.0, CPU).point()
    Kp = (xi @ xi.T / 64 + 1) ** 3
    assert kid == pytest.approx(2 * (_brute_u(Kp) - Kp.mean()), rel=1e-9)   # = 2 (U - V) < 0
    assert kid < 0 and abs(kid) < 0.01 * Kp.mean()


def test_mean_replicates_nan_aware():
    v = np.array([1.0, np.nan, 3.0])
    idx = torch.tensor([[0, 0, 2], [1, 1, 1]])
    r = M.mean_replicates(v, idx)
    assert r[0] == pytest.approx(5 / 3) and np.isnan(r[1])
    assert M.mean_replicates(v, None)[0] == pytest.approx(2.0)
