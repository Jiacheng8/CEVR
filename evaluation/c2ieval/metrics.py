"""Metric estimators with bootstrap replicates.

Every estimator takes the generated features X (n) and a FIXED reference set Y, and exposes
    point()            -> value on the full generated set
    replicates(idx)    -> values on bootstrap resamples idx (B, n) of the generated set
so the same index matrix can be shared by all metrics (and by two configurations in a
paired comparison).

Duplicates in a bootstrap resample: within-set U-statistic terms average over pairs of
DISTINCT original images (pairs of copies of the same image are excluded, the resampling
analogue of i != j); otherwise k(x, x) terms would inflate the resampled statistic.

CMMD
    k(x, y) = exp(-||x - y||^2 / (2 sigma^2)) on L2-normalized CLIP embeddings, sigma = 10, x 1000.
    `unbiased`: MMD^2_u = mean_{i!=j} k(x_i,x_j) + mean_{i!=j} k(y_i,y_j) - 2 mean_{i,j} k(x_i,y_j).
    `official`: the estimator of google-research/cmmd and cmmd-pytorch (means over the full
                kernel matrices, diagonals included = the biased V-statistic).
KID / KD-DINOv2
    clean-fid's `kernel_distance` (= dgm-eval's compute_mmd): k(x, y) = (x.y / d + 1)^3, for each
    of S subsets draw m = min(n_gen, n_ref, 1000) reference and m generated features without
    replacement, take the unbiased MMD^2, average. The subsets are drawn with
    np.random.RandomState(seed) in clean-fid's call order, so the point estimate equals
    clean-fid's after np.random.seed(seed). When m == n_gen the generated "subset" is a
    permutation of the whole set, so KID = U(K_xx) + mean_s U(K_{R_s R_s}) - 2 mean_s mean K_{x R_s};
    the reference terms are fixed numbers and bootstrap replicates only re-weight K_xx and a
    per-image vector (exact, cheap).
FID
    point: cleanfid.fid.frechet_distance(mu, Sigma) (float64). Bootstrap (and fallback):
    tr sqrt(S1 S2) = sum sqrt(eig(Xc S2 Xc^T / (n-1))) with Xc the centered resample, an exact
    identity that needs one n x n eigen-decomposition per replicate.
"""
from __future__ import annotations

import logging

import numpy as np
import torch

log = logging.getLogger(__name__)


def _t(x, device) -> torch.Tensor:
    """-> float64 tensor on `device`. numpy inputs are uploaded as they are and converted on the
    device (large fresh host allocations can be extremely slow on a memory-pressured host)."""
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.float64)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)    # read-only buffers from the feature store
        return torch.from_numpy(np.ascontiguousarray(x)).to(device).double()


def l2n_t(X: torch.Tensor) -> torch.Tensor:
    return X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)


# Inner products are computed in float32 on CUDA (TF32 disabled; the reference CMMD and clean-fid
# code compute in float32 as well) because consumer GPUs have little float64 throughput. Kernel
# values, sums and everything downstream are float64. On CPU everything is float64.
GRAM_FP32_ON_CUDA = True


def gram(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if GRAM_FP32_ON_CUDA and a.is_cuda:
        return (a.float() @ b.float().T).double()
    return a @ b.T


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def rbf(a: torch.Tensor, b: torch.Tensor, sigma: float) -> torch.Tensor:
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * gram(a, b)
    return torch.exp(-sq / (2 * sigma ** 2))


def poly(a: torch.Tensor, b: torch.Tensor, degree: int = 3, gamma: float | None = None, coef0: float = 1.0):
    g = 1.0 / a.shape[1] if gamma is None else gamma
    return (g * gram(a, b) + coef0) ** degree


def counts_from_idx(idx: torch.Tensor, n: int) -> torch.Tensor:
    c = torch.zeros(idx.shape[0], n, dtype=torch.float64, device=idx.device)
    c.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float64))
    return c


def u_within(K: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Mean of K over pairs of distinct original images, weighted by resample counts C (B, n)."""
    diag = K.diagonal()
    num = ((C @ K) * C).sum(1) - (C * C) @ diag
    den = C.sum(1) ** 2 - (C * C).sum(1)
    return torch.where(den > 0, num / den.clamp_min(1), torch.full_like(num, float("nan")))


def kernel_sums(fn, Y: torch.Tensor, chunk: int = 2048) -> tuple[float, float]:
    """(sum over all pairs, sum of the diagonal) of fn(Y, Y) without materializing it."""
    tot, dg = 0.0, 0.0
    n = Y.shape[0]
    for s in range(0, n, chunk):
        k = fn(Y[s:s + chunk], Y)
        tot += float(k.sum())
        r = torch.arange(s, min(s + chunk, n), device=Y.device)
        dg += float(k[r - s, r].sum())
    return tot, dg


def kernel_rowsum_against(fn, X: torch.Tensor, Y: torch.Tensor, weights: torch.Tensor | None = None,
                          chunk: int = 4096) -> torch.Tensor:
    """sum_j w_j fn(x_i, y_j) for every i."""
    out = torch.zeros(X.shape[0], dtype=torch.float64, device=X.device)
    for s in range(0, Y.shape[0], chunk):
        k = fn(X, Y[s:s + chunk])
        out += k.sum(1) if weights is None else k @ weights[s:s + chunk]
    return out


# ============================================================================= CMMD

class CMMD:
    def __init__(self, x: np.ndarray, y: np.ndarray, sigma: float, scale: float, device,
                 ref_const: dict | None = None):
        X, Y = l2n_t(_t(x, device)), l2n_t(_t(y, device))
        self.scale, self.n = scale, X.shape[0]
        fn = lambda a, b: rbf(a, b, sigma)  # noqa: E731
        self.Kxx = fn(X, X)
        self.kxy = kernel_rowsum_against(fn, X, Y) / Y.shape[0]          # per generated image
        if ref_const is None:
            tot, dg = kernel_sums(fn, Y)
            m = Y.shape[0]
            ref_const = {"kyy_u": (tot - dg) / (m * (m - 1)), "kyy_v": tot / (m * m)}
        self.ref_const = ref_const

    def point(self, estimator: str = "unbiased") -> float:
        return float(self.replicates(None, estimator)[0])

    def point_official(self) -> float:
        return float(self.scale * (self.Kxx.mean() + self.ref_const["kyy_v"] - 2 * self.kxy.mean()))

    def replicates(self, idx: torch.Tensor | None, estimator: str = "unbiased") -> np.ndarray:
        C = (torch.ones(1, self.n, dtype=torch.float64, device=self.Kxx.device) if idx is None
             else counts_from_idx(idx.to(self.Kxx.device), self.n))
        cross = 2 * (C @ self.kxy) / C.sum(1)
        if estimator == "unbiased":
            v = u_within(self.Kxx, C) + self.ref_const["kyy_u"] - cross
        elif estimator == "official":   # V-statistic: the resample is treated as a plain sample (as the reference code would)
            v = ((C @ self.Kxx) * C).sum(1) / C.sum(1) ** 2 + self.ref_const["kyy_v"] - cross
        else:
            raise ValueError(estimator)
        return (self.scale * v).cpu().numpy()


# ============================================================================= KID / KD

class SubsetPolyMMD:
    """clean-fid kernel_distance(feats1=gen, feats2=ref) with deterministic subsets + bootstrap."""

    def __init__(self, x: np.ndarray, y: np.ndarray, degree: int, gamma, coef0: float, num_subsets: int,
                 max_subset_size: int, seed: int, scale: float, device, ref_cache: dict | None = None,
                 ref_cache_key: str | None = None, general_path_subsets: int = 10):
        X, Y = _t(x, device), _t(y, device)
        self.n, N = X.shape[0], Y.shape[0]
        self.m = min(self.n, N, int(max_subset_size))
        self.S, self.scale, self.device = int(num_subsets), scale, device
        fn = lambda a, b: poly(a, b, degree, gamma, coef0)  # noqa: E731
        rs = np.random.RandomState(seed)
        self.ref_idx, self.gen_idx = [], []
        for _ in range(self.S):                     # same call order as clean-fid
            self.ref_idx.append(rs.choice(N, self.m, replace=False))
            self.gen_idx.append(rs.choice(self.n, self.m, replace=False))
        key = f"{ref_cache_key}|m={self.m}|S={self.S}|seed={seed}" if ref_cache_key else None
        if ref_cache is not None and key in ref_cache:
            self.kyy_s = np.asarray(ref_cache[key])
        else:
            self.kyy_s = np.empty(self.S)
            for s, r in enumerate(self.ref_idx):
                Yr = Y[torch.as_tensor(r, device=device)]
                K = fn(Yr, Yr)
                self.kyy_s[s] = float((K.sum() - K.diagonal().sum()) / (self.m * (self.m - 1)))
            if ref_cache is not None and key:
                ref_cache[key] = self.kyy_s.tolist()
        self.Kxx = fn(X, X)
        self.fast = self.m == self.n
        if self.fast:
            cnt = np.bincount(np.concatenate(self.ref_idx), minlength=N).astype(np.float64)
            self.w = kernel_rowsum_against(fn, X, Y, _t(cnt, device)) / (self.S * self.m)
        else:
            self.Kxy = fn(X, Y)                     # n x N, only for n > max_subset_size
            self.gp_subsets = int(general_path_subsets)

    def point(self) -> float:
        if self.fast:
            return float(self.replicates(None)[0])
        t = 0.0
        for r, g in zip(self.ref_idx, self.gen_idx):
            gi = torch.as_tensor(g, device=self.device)
            ri = torch.as_tensor(r, device=self.device)
            Kg = self.Kxx[gi][:, gi]
            t += float((Kg.sum() - Kg.diagonal().sum()) / (self.m * (self.m - 1))
                       - 2 * self.Kxy[gi][:, ri].mean())
        return float(self.scale * (t / self.S + self.kyy_s.mean()))

    def replicates(self, idx: torch.Tensor | None) -> np.ndarray:
        if self.fast:
            C = (torch.ones(1, self.n, dtype=torch.float64, device=self.Kxx.device) if idx is None
                 else counts_from_idx(idx.to(self.Kxx.device), self.n))
            v = u_within(self.Kxx, C) + float(self.kyy_s.mean()) - 2 * (C @ self.w) / C.sum(1)
            return (self.scale * v).cpu().numpy()
        if idx is None:
            return np.array([self.point()])
        # general path (n_gen > max_subset_size): subsets of the resample, fewer subsets per replicate
        idx = idx.to(self.device)
        out = np.empty(idx.shape[0])
        S = min(self.S, self.gp_subsets)
        for b in range(idx.shape[0]):
            t = 0.0
            for s in range(S):
                orig = idx[b][torch.as_tensor(self.gen_idx[s], device=self.device)]
                K = self.Kxx[orig][:, orig]
                mask = orig[:, None] != orig[None, :]
                t += float((K * mask).sum() / mask.sum().clamp_min(1)) + self.kyy_s[s] \
                    - 2 * float(self.Kxy[orig][:, torch.as_tensor(self.ref_idx[s], device=self.device)].mean())
            out[b] = self.scale * t / S
        return out


# ============================================================================= FID

class FID:
    def __init__(self, x: np.ndarray, y: np.ndarray, device, ref_stats: dict | None = None):
        self.device = device
        X = _t(x, device)
        self.n = X.shape[0]
        if ref_stats is None:
            Y = _t(y, device)
            mu = Y.mean(0)
            Yc = Y - mu
            ref_stats = {"mu": mu.cpu().numpy(), "sigma": (Yc.T @ Yc / (Y.shape[0] - 1)).cpu().numpy()}
        self.mu2, self.S2 = ref_stats["mu"], ref_stats["sigma"]
        self.ref_stats = ref_stats
        S2 = _t(self.S2, device)
        self.X = X
        self.P = X @ S2 @ X.T          # n x n
        self.Q = X @ X.T
        self.trS2 = float(np.trace(self.S2))
        self.mu2_t = _t(self.mu2, device)

    def point_cleanfid(self) -> float:
        from cleanfid import fid as cfid
        if self.n < 2:
            return float("nan")
        x = self.X.cpu().numpy()
        mu1, s1 = x.mean(0), np.cov(x, rowvar=False)
        try:
            return float(cfid.frechet_distance(mu1, s1, self.mu2, self.S2))
        except ValueError as e:  # imaginary component (tiny n)
            log.warning("clean-fid frechet_distance failed (%s); using the eigenvalue form", e)
            return float(self.replicates(None)[0])

    def point(self) -> float:
        return float(self.replicates(None)[0])

    @torch.no_grad()
    def replicates(self, idx: torch.Tensor | None, chunk: int = 50) -> np.ndarray:
        n = self.n
        if n < 2:
            return np.full(1 if idx is None else idx.shape[0], np.nan)
        if idx is None:
            idx = torch.arange(n).unsqueeze(0)
        idx = idx.to(self.device)
        out = []
        for s in range(0, idx.shape[0], chunk):
            I = idx[s:s + chunk]
            P = self.P[I[:, :, None], I[:, None, :]]
            Q = self.Q[I[:, :, None], I[:, None, :]]
            P = P - P.mean(1, keepdim=True) - P.mean(2, keepdim=True) + P.mean((1, 2), keepdim=True)
            trS1 = (Q.diagonal(dim1=1, dim2=2).sum(1) - Q.sum((1, 2)) / n) / (n - 1)
            ev = torch.linalg.eigvalsh(P / (n - 1)).clamp_min(0)
            mu = self.X[I].mean(1)
            d = ((mu - self.mu2_t) ** 2).sum(1)
            out.append((d + trS1 + self.trS2 - 2 * ev.sqrt().sum(1)).cpu().numpy())
        return np.concatenate(out)


# ============================================================================= per-image

def per_image_values(gen: dict, src: dict | None, src_gallery_dino: np.ndarray | None, own_index: np.ndarray | None,
                     class_idx: list[int], labels: np.ndarray, text: np.ndarray | None, has_text: np.ndarray,
                     clipscore_w: float, ks=(1, 5)) -> dict[str, np.ndarray]:
    """Per generated image values (NaN = not applicable for that image)."""
    n = gen["clip"].shape[0]
    out: dict[str, np.ndarray] = {}
    if src is not None:
        out["pair_dino"] = (l2n(gen["dino"]) * l2n(src["dino"])).sum(1)
        out["pair_clip"] = (l2n(gen["clip"]) * l2n(src["clip"])).sum(1)
    if src_gallery_dino is not None and own_index is not None:
        sims = (torch.from_numpy(l2n(gen["dino"])) @ torch.from_numpy(l2n(src_gallery_dino)).T).numpy()  # n x 500
        own = sims[np.arange(n), own_index]
        rank = (sims > own[:, None]).sum(1)                                     # 0 = nearest neighbour
        for k in ks:
            out[f"r{k}"] = (rank < k).astype(np.float64)
    logits10 = gen["cls"][:, class_idx]
    out["class_acc"] = (logits10.argmax(1) == labels).astype(np.float64)
    cs = np.full(n, np.nan)
    if text is not None and has_text.any():
        cos = (l2n(gen["clip"][has_text]) * l2n(text)).sum(1)
        cs[has_text] = clipscore_w * np.maximum(cos, 0)
    out["clipscore"] = cs
    return out


def mean_replicates(v: np.ndarray, idx: torch.Tensor | None) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    mask = ~np.isnan(v)
    if not mask.any():
        return np.full(1 if idx is None else idx.shape[0], np.nan)
    if idx is None:
        return np.array([v[mask].mean()])
    C = counts_from_idx(idx.cpu(), len(v)).numpy()
    vm = np.where(mask, v, 0.0)
    den = C @ mask.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (C @ vm) / den, np.nan)


# ============================================================================= bootstrap helpers

def bootstrap_idx(n: int, n_boot: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.integers(0, n, size=(n_boot, n)), dtype=torch.long)


def ci(samples: np.ndarray, level: float) -> tuple[float, float]:
    s = np.asarray(samples, dtype=np.float64)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))
