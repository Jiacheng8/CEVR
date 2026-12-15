# Evaluation

How close a set of generated images is to the real scene10 photographs. Each (harness, drawer) set has about 100
images, so the evaluation uses estimators that are reliable at that size: unbiased MMD estimators (CMMD, KID,
KD-DINOv2) and per-image averages. FID is reported for reference only (biased below 2,048 samples).

```bash
python evaluate.py --config config.yaml --harness s10_canvas2d_fin s10_plain_fin s10_ours_fin \
    --model astra-6.2 --turns final --no-plot --device cuda:0
python evaluate.py --compare s10_ours_fin/astra-6.2 s10_canvas2d_fin/astra-6.2   # paired bootstrap of A - B
```

`config.yaml` holds every parameter that affects a number: preprocessing, model weights, kernel parameters,
bootstrap counts and seeds. Changing a parameter invalidates the affected caches automatically. Results go to
`harness/outputs/report/eval_scene10/`; features are cached in `cache/eval/` (delete it to recompute everything).
Set `IMAGENET_ROOT` (see the top-level README).

The paper's main table comes from `scripts/metric_battery.py`, which reuses this package's preprocessing, feature
extractors and estimators.

## Metrics (95% bootstrap intervals)

| metric | definition | better |
|---|---|---|
| CMMD | MMD² with a Gaussian RBF kernel (σ = 10) on L2-normalized CLIP ViT-L/14@336 image features, ×1000. `cmmd` is the unbiased U-statistic; `cmmd_official` is the V-statistic of google-research/cmmd and cmmd-pytorch | lower |
| KID | unbiased cubic-polynomial MMD² on clean-fid Inception-v3 features; subset size min(n, 1000), 100 subsets, ×1000 | lower |
| KD-DINOv2 | the KID estimator on DINOv2 ViT-L/14 CLS features (not normalized, as in dgm-eval), unscaled | lower |
| FID | clean-fid Inception features, Fréchet distance (exact eigenvalue form); biased below 2,048 samples | lower |
| paired DINOv2 / CLIP | cosine similarity between each generated image and its own source photo, averaged | higher |
| R@1 / R@5 | DINOv2 nearest-neighbour retrieval of the source photo among all sources | higher |
| class accuracy | timm `convnextv2_base.fcmae_ft_in22k_in1k`, 10-way over the scene10 classes | higher |
| CLIPScore | 100 × max(cos(image, caption), 0), CLIP ViT-L/14@336; captions over 77 tokens are truncated and counted | higher |

Distribution metrics compare the generated set with the 12,790 reference photos. Generated and real images go
through the same preprocessing (`c2ieval/preprocess.py`): RGB, center-crop to square, PIL bicubic resize to 224.

Confidence intervals: the reference set is fixed and the generated set is resampled 1,000 times (2.5 / 97.5
percentiles). Within-set kernel terms only pair distinct source images, so duplicated draws do not inflate the
statistic. `--compare` resamples the common image ids once and applies the same indices to both sets. All randomness
comes from fixed seeds in `config.yaml`.

## Tests

```bash
python -m pytest tests/test_core.py -q
```

The tests cover preprocessing, CMMD / KID / FID against brute-force implementations, clean-fid, and the official
CMMD code (`third_party/`, verbatim copies used only by these tests; the JAX parity test needs `jax[cpu]`), plus the
bootstrap.

## Code

```
evaluate.py            command line
config.yaml            all parameters
c2ieval/preprocess.py  one preprocessing function for generated and real images
c2ieval/data.py        sources / reference / captions, scan of the harness outputs
c2ieval/features.py    feature extraction (CLIP, DINOv2, Inception, classifier, text) with a per-image cache
c2ieval/metrics.py     CMMD, KID / KD, FID, per-image metrics, bootstrap
c2ieval/pipeline.py    baselines, result cache, per-row evaluation, paired comparison
c2ieval/report.py      summary / per-class tables / curves / comparison reports
```
