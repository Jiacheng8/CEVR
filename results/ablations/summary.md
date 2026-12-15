# Ablations — scene10

Drawer astra-6.2 (medium reasoning, 32k output tokens), 6 turns, 512×512; judge sol-6.2 where a variant has one.
Evaluator and reference set as in the main table (12,790 scene10 reference photos; `scripts/ablations/abl_eval.py`
reuses the `metric_battery` estimators and reproduces the main table's numbers exactly, max deviation 0).
Every image gets the main table's finishing (`camera_jpeg`: auto-levels + saturation ×0.9 + JPEG q60) except in
experiment 1. Statistics: paired bootstrap over captions (sorted caption ids, 1,000 resamples, seed 0, 95% percentile
interval); `*` = the interval excludes 0.
**Stars on FD-DINOv2, FD-CLIP, Recall and Coverage are not reliable:** resampling repeats images, which shifts these
estimators, and the single-set bootstrap intervals of FD and Coverage do not contain their own point estimates (e.g. full
harness n=100: FD-DINOv2 1742, interval 1917-2132). This is the main table's bootstrap code, so its stars on those
columns have the same problem. CMMD, KD-DINOv2, KID, Color KD and Realism are not affected. No correction for multiple comparisons. Δ = variant − reference, so for ↓ metrics a negative Δ is better.
Experiments 2–4 use the fixed 50-caption subset (first 5 captions per class of the main 100, `caption_ids.json`
`ids50`); experiments 0, 1 and 5 use all 100 main captions. Cost = API cost per image (drawer + judge); time = median
wall time per image (renders included; the host was heavily loaded during parts of all runs, so times are noisy).

## 0. Main ablation table (experiments 2–5)

Δ columns: against the full harness on the same captions (for the "judge-picked turn" rows against the full
harness's judge-picked turn; for the replays against the full harness's own images, n=100).

| exp | variant | n | CMMD ↓ | KD-DINOv2 ↓ | KID ↓ | Color KD ↓ | FD-DINOv2 ↓ | FD-CLIP ↓ | Realism ↑ | Recall ↑ | Coverage x100 ↑ | $/image | median s | mean turns | ΔCMMD vs full [95% CI] | ΔKD-DINOv2 vs full [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | Full harness (paintover_judge_tools) | 50 | 0.929 | 0.396 | 5.83 | 0.411 | 2074 | 154.5 | 0.783 | 0.894 | 0.60 | 1.11 | 532 | 5.9 | - | - |
| 2 | Full harness, judge-picked turn | 50 | 0.927 | 0.400 | 5.61 | 0.364 | 2075 | 153.8 | 0.782 | 0.900 | 0.59 | - | - | - | -0.001 [-0.031, +0.028] | +0.004 [-0.009, +0.019] |
| 2 | No judge (paintover_tools) | 50 | 0.905 | 0.448 | 3.00 | 0.279 | 2110 | 153.9 | 0.769 | 0.860 | 0.55 | 0.50 | 294 | 4.4 | -0.023 [-0.089, +0.044] | +0.053 [-0.010, +0.108] |
| 3 | No parts / scene kit (paintover_judge_noparts) | 50 | 0.903 | 0.417 | 3.75 | 0.267 | 2080 | 153.5 | 0.776 | 0.852 | 0.45 | 1.11 | 644 | 5.8 | -0.025 [-0.105, +0.049] | +0.021 [-0.054, +0.102] |
| 3 | No parts / scene kit, judge-picked turn | 50 | 0.911 | 0.400 | 4.05 | 0.287 | 2071 | 154.0 | 0.780 | 0.861 | 0.48 | - | - | - | -0.016 [-0.094, +0.054] | -0.000 [-0.073, +0.073] |
| 4 | Canvas 2D | 50 | 1.027 | 0.850 | 9.17 | 1.292 | 2174 | 161.6 | 0.758 | 0.797 | 0.40 | 0.34 | 282 | 5.2 | +0.099 [-0.005, +0.206] | +0.454 [+0.324, +0.597]* |
| 4 | Canvas 2D + judge (canvas2d_judge) | 50 | 0.989 | 0.789 | 6.77 | 0.893 | 2157 | 158.1 | 0.747 | 0.810 | 0.33 | 0.65 | 327 | 6.0 | +0.061 [-0.043, +0.158] | +0.394 [+0.254, +0.549]* |
| 4 | Canvas 2D + judge, last turn | 50 | 0.987 | 0.782 | 7.27 | 0.897 | 2155 | 158.4 | 0.746 | 0.814 | 0.36 | - | - | - | +0.059 [-0.040, +0.154] | +0.387 [+0.253, +0.531]* |
| 5 | Full harness (paintover_judge_tools) | 100 | 0.911 | 0.457 | 7.07 | 0.385 | 1742 | 129.4 | 0.788 | 0.756 | 1.27 | - | - | - | - | - |
| 5 | Replay, development on (control) | 100 | 0.914 | 0.454 | 7.43 | 0.387 | 1742 | 129.7 | 0.788 | 0.766 | 1.27 | - | - | - | +0.003 [-0.007, +0.012] | -0.002 [-0.013, +0.007] |
| 5 | Replay, no development (no haze, no metering) | 100 | 0.900 | 0.462 | 7.59 | 0.498 | 1750 | 129.3 | 0.786 | 0.751 | 1.23 | - | - | - | -0.011 [-0.031, +0.009] | +0.005 [-0.008, +0.020] |

All 9 metrics, the comparisons that answer each experiment:

| comparison (n=50 unless noted) | CMMD | KD-DINOv2 | KID | Color KD | FD-DINOv2 | FD-CLIP | Realism | Recall | Coverage x100 |
|---|---|---|---|---|---|---|---|---|---|
| No judge (paintover_tools) − Full harness (paintover_judge_tools) | -0.023 [-0.089, +0.044] | +0.053 [-0.010, +0.108] | -2.83 [-7.23, +0.27] | -0.132 [-0.447, +0.125] | +36.04 [+0.96, +72.46]* | -0.51 [-4.37, +3.12] | -0.014 [-0.033, +0.004] | -0.034 [-0.051, +0.006] | -0.055 [-0.117, +0.047] |
| No judge (paintover_tools) − Full harness, judge-picked turn | -0.022 [-0.085, +0.042] | +0.048 [-0.013, +0.109] | -2.61 [-6.58, +0.43] | -0.086 [-0.368, +0.162] | +35.94 [+0.74, +73.88]* | +0.13 [-3.86, +3.83] | -0.014 [-0.032, +0.004] | -0.040 [-0.052, -0.000]* | -0.047 [-0.109, +0.047] |
| No parts / scene kit (paintover_judge_noparts) − Full harness (paintover_judge_tools) | -0.025 [-0.105, +0.049] | +0.021 [-0.054, +0.102] | -2.08 [-6.28, +0.86] | -0.145 [-0.510, +0.216] | +5.46 [-31.23, +48.04] | -0.92 [-4.50, +2.71] | -0.007 [-0.028, +0.014] | -0.042 [-0.065, +0.024] | -0.149 [-0.180, -0.008]* |
| No parts / scene kit, judge-picked turn − Full harness, judge-picked turn | -0.016 [-0.094, +0.054] | -0.000 [-0.073, +0.073] | -1.56 [-5.55, +1.55] | -0.077 [-0.419, +0.291] | -3.27 [-35.34, +38.71] | +0.19 [-3.32, +3.64] | -0.003 [-0.023, +0.018] | -0.038 [-0.041, +0.027] | -0.109 [-0.172, +0.023] |
| Canvas 2D + judge (canvas2d_judge) − Canvas 2D | -0.038 [-0.114, +0.032] | -0.060 [-0.188, +0.059] | -2.41 [-6.72, +1.76] | -0.398 [-0.853, -0.104]* | -16.16 [-75.20, +55.19] | -3.51 [-7.96, +0.10] | -0.011 [-0.033, +0.013] | +0.013 [-0.045, +0.070] | -0.070 [-0.117, +0.008] |
| Canvas 2D + judge, last turn − Canvas 2D | -0.040 [-0.116, +0.028] | -0.067 [-0.196, +0.047] | -1.90 [-6.02, +2.18] | -0.395 [-0.880, -0.083]* | -18.22 [-76.97, +54.55] | -3.14 [-7.65, +0.68] | -0.012 [-0.034, +0.012] | +0.017 [-0.043, +0.066] | -0.039 [-0.102, +0.031] |
| Canvas 2D + judge (canvas2d_judge) − Full harness (paintover_judge_tools) | +0.061 [-0.043, +0.158] | +0.394 [+0.254, +0.549]* | +0.93 [-4.94, +6.79] | +0.482 [-0.386, +1.651] | +83.04 [+19.99, +125.38]* | +3.62 [-0.56, +7.98] | -0.036 [-0.060, -0.011]* | -0.084 [-0.163, -0.069]* | -0.274 [-0.281, -0.031]* |
| Full harness (paintover_judge_tools) − Canvas 2D | -0.099 [-0.206, +0.005] | -0.454 [-0.597, -0.324]* | -3.34 [-9.05, +2.44] | -0.881 [-2.209, +0.129] | -99.20 [-155.55, -9.92]* | -7.13 [-12.53, -2.71]* | +0.025 [+0.002, +0.050]* | +0.097 [+0.068, +0.173]* | +0.203 [-0.023, +0.227] |
| Replay, no development (no haze, no metering) − Replay, development on (control) | -0.014 [-0.037, +0.008] | +0.007 [-0.006, +0.024] | +0.16 [-0.61, +1.00] | +0.110 [+0.008, +0.230]* | +8.82 [+0.99, +13.23]* | -0.36 [-1.37, +0.52] | -0.002 [-0.004, +0.000] | -0.015 [-0.018, +0.012] | -0.039 [-0.055, +0.000] |

## 1. Finishing breakdown (100 captions, free)

CMMD / KD-DINOv2 / Color KD for 3 methods × 4 finishing settings. "levels" = auto-levels (0.5/99.5 % luminance
percentiles, gain ≤ 1.6) + saturation ×0.9; "JPEG" = JPEG q60 4:2:0; "both" = `camera_jpeg` = the main table.
Unfinished images: Canvas 2D and Raw Blender `final.png`, Ours `final_raw.png` (what the main table finishes).

| method | none | levels only | JPEG only | both |
|---|---|---|---|---|
| Canvas 2D | 1.189 / 1.179 / 5.633 | 1.054 / 1.089 / 1.821 | 1.125 / 0.928 / 5.563 | 1.050 / 0.874 / 1.609 |
| Raw Blender | 1.726 / 0.977 / 2.335 | 1.224 / 0.905 / 1.120 | 1.327 / 0.748 / 2.346 | 1.037 / 0.698 / 1.073 |
| Ours | 1.536 / 0.698 / 1.125 | 1.135 / 0.668 / 0.400 | 1.154 / 0.474 / 1.135 | 0.911 / 0.457 / 0.385 |

Effect of each step (paired, same method, n=100):

| method | levels only − none | JPEG only − none | both − none |
|---|---|---|---|
| Canvas 2D | CMMD -0.135 [-0.166, -0.110]*<br>KD -0.090 [-0.119, -0.064]* | CMMD -0.064 [-0.117, -0.005]*<br>KD -0.251 [-0.321, -0.192]* | CMMD -0.139 [-0.217, -0.071]*<br>KD -0.305 [-0.395, -0.230]* |
| Raw Blender | CMMD -0.502 [-0.563, -0.439]*<br>KD -0.072 [-0.092, -0.054]* | CMMD -0.399 [-0.464, -0.337]*<br>KD -0.229 [-0.304, -0.170]* | CMMD -0.689 [-0.781, -0.599]*<br>KD -0.279 [-0.364, -0.214]* |
| Ours | CMMD -0.402 [-0.463, -0.342]*<br>KD -0.030 [-0.047, -0.017]* | CMMD -0.382 [-0.453, -0.312]*<br>KD -0.224 [-0.306, -0.160]* | CMMD -0.625 [-0.713, -0.534]*<br>KD -0.241 [-0.323, -0.178]* |

Ours against the baselines under each finishing setting:

| finishing | Ours − Canvas 2D: ΔCMMD | ΔKD-DINOv2 | Ours − Raw Blender: ΔCMMD | ΔKD-DINOv2 |
|---|---|---|---|---|
| none | +0.347 [+0.220, +0.474]* | -0.481 [-0.614, -0.364]* | -0.190 [-0.303, -0.072]* | -0.279 [-0.387, -0.182]* |
| levels only | +0.081 [-0.021, +0.188] | -0.421 [-0.543, -0.317]* | -0.089 [-0.174, -0.001]* | -0.237 [-0.348, -0.142]* |
| JPEG only | +0.029 [-0.077, +0.129] | -0.454 [-0.565, -0.355]* | -0.173 [-0.271, -0.082]* | -0.274 [-0.376, -0.192]* |
| both | -0.139 [-0.226, -0.056]* | -0.418 [-0.520, -0.326]* | -0.126 [-0.205, -0.052]* | -0.241 [-0.334, -0.160]* |

Tone of the unfinished images (means over the 100 images; real photographs = the 100 source photos, evaluation side only):

| set (before finishing) | luminance mean | contrast (luma std) | saturation | black point (p0.5) | white point (p99.5) | auto-levels gain | gain capped at 1.6 |
|---|---|---|---|---|---|---|---|
| Canvas 2D | 0.568 | 0.180 | 0.297 | 0.197 | 0.919 | 1.38 | 15% |
| Raw Blender | 0.511 | 0.169 | 0.255 | 0.108 | 0.782 | 1.46 | 30% |
| Ours | 0.488 | 0.182 | 0.271 | 0.088 | 0.814 | 1.37 | 18% |
| Real photographs (sources) | 0.471 | 0.234 | 0.340 | 0.042 | 0.934 | 1.14 | 2% |

All 9 metrics:

| method | finishing | CMMD | KD-DINOv2 | KID | Color KD | FD-DINOv2 | FD-CLIP | Realism | Recall | Coverage x100 |
|---|---|---|---|---|---|---|---|---|---|---|
| Canvas 2D | none | 1.189 | 1.179 | 8.76 | 5.633 | 1905 | 141.4 | 0.745 | 0.525 | 0.63 |
| Canvas 2D | levels only | 1.054 | 1.089 | 9.10 | 1.821 | 1881 | 136.5 | 0.749 | 0.544 | 0.67 |
| Canvas 2D | JPEG only | 1.125 | 0.928 | 8.15 | 5.563 | 1859 | 138.0 | 0.754 | 0.591 | 0.70 |
| Canvas 2D | both | 1.050 | 0.874 | 8.05 | 1.609 | 1839 | 136.7 | 0.757 | 0.602 | 0.73 |
| Raw Blender | none | 1.726 | 0.977 | 8.68 | 2.335 | 1879 | 159.1 | 0.754 | 0.534 | 0.61 |
| Raw Blender | levels only | 1.224 | 0.905 | 9.11 | 1.120 | 1865 | 143.4 | 0.756 | 0.550 | 0.62 |
| Raw Blender | JPEG only | 1.327 | 0.748 | 9.74 | 2.346 | 1839 | 147.4 | 0.763 | 0.600 | 0.74 |
| Raw Blender | both | 1.037 | 0.698 | 9.91 | 1.073 | 1829 | 138.7 | 0.764 | 0.620 | 0.73 |
| Ours | none | 1.536 | 0.698 | 6.37 | 1.125 | 1786 | 150.7 | 0.780 | 0.663 | 1.16 |
| Ours | levels only | 1.135 | 0.668 | 6.23 | 0.400 | 1777 | 137.0 | 0.782 | 0.670 | 1.17 |
| Ours | JPEG only | 1.154 | 0.474 | 7.63 | 1.135 | 1749 | 138.8 | 0.786 | 0.755 | 1.22 |
| Ours | both | 0.911 | 0.457 | 7.07 | 0.385 | 1742 | 129.4 | 0.788 | 0.756 | 1.27 |

## Picked turn vs last turn (check on the main table, 100 captions, free)

| drawer | images whose picked turn ≠ last turn | CMMD last → picked | KD-DINOv2 last → picked | Δ CMMD [95% CI] | Δ KD-DINOv2 [95% CI] | other metrics with a significant Δ |
|---|---|---|---|---|---|---|
| astra-6.2 | 24 / 100 | 0.911 → 0.908 | 0.457 → 0.462 | -0.002 [-0.028, +0.021] | +0.005 [-0.007, +0.018] | Color KD -0.075 (better) |
| sol-6.2 | 25 / 100 | 0.935 → 0.939 | 0.513 → 0.515 | +0.004 [-0.020, +0.029] | +0.002 [-0.015, +0.020] | FD-DINOv2 -14.239 (better) |

## What each variant changes

Frozen defaults (`canvas2d`, `blender_plain`, `paintover_judge_tools`, `paintover_tools`, `paintover_judge`, their
prompts) were not edited; every ablation is a new, separately named variant. New entries are only in
`harness/config_scene10.yaml`. The uncommitted `FIX_LIMITS` paragraph in `harness/core/judge.py` predates the main
run (file dated Dec 1) and is part of the judge in all judge runs.

**Experiment 1 — finishing (offline).** `harness/core/finishing.py`: new `finish(u8, levels=True, compress=True)`;
`camera_jpeg(u8)` is now `finish(u8)` and was checked to be bit-identical to the old function. Script
`scripts/ablations/exp1_finishing.py`; images in `harness/outputs/ablations/exp1_finishing/`. No API calls.

**Experiment 2 — no judge (`paintover_tools`, existing variant, no code change).** Prompt
`prompts/paintover_tools.txt` = `paintover_judge_tools.txt` minus the 2-line editor paragraph ("After every render
an independent photo editor also reviews …"). The drawer's own check stays ("first write down the 3 things that most
give the current image away as computer graphics … then fix them"). No judge, so the output is the last turn
(`final_raw.png`).

**Experiment 3 — no parts / no scene kit (`paintover_judge_noparts`, new).**
- `harness/renderers/paintover/blender_runner.py`: job option `kit: {scene_kit: false}` stops the two helper modules
  `photokit_scenes` and `photokit_parts` from being loaded into the script's namespace (default unchanged: loaded).
- Removed helpers (calling them raises NameError): from `photokit_scenes` street, room, terrain, forest, studio, car,
  dog, person, water, fog, glazing, truss, cable; all 18 of `photokit_parts`: surface, uv_metric, wall, roof, window,
  door, planks, railing, panel, wheel, loft, fin, ladder, lamp, sign, rock, snow_cover, reeds.
- Kept (base photokit): box, sphere, cylinder, cone, plane, torus, tube, lathe, extrude, blob, text, mesh_object,
  copy, scatter, hair, lawn, tree, mat, sky, world, camera, lights, flash, ground, capture, height_at; the JS
  paint-over; the judge; development and finishing.
- Prompt `prompts/paintover_judge_noparts.txt` = `paintover_judge_tools.txt` with the three includes
  `stage3d_parts.txt`, `tools_extra.txt` (water, fog, glazing, truss, cable docs) and `parts.txt` (the 18 parts)
  replaced by `prompts/paintover/stage3d_noparts.txt` = `stage3d_parts.txt` minus its "Whole surroundings" line
  (street / room / terrain / forest / studio / car docs). 18,421 → 6,092 characters of tool documentation.
- Judge option `no_scene_kit: true`: the judge's helper list drops " street(), room(), terrain(), forest(), studio(),
  car()," (otherwise it would suggest calls that no longer exist); nothing else in the judge prompt changes.
- (`paintover_judge` was not used: it keeps the scene kit and adds dog/car, so it is not this ablation.)

**Experiment 4 — Canvas 2D + judge (`canvas2d_judge`, new).**
- Drawer prompt `prompts/canvas2d_judge.txt` = `canvas2d.txt` + one paragraph before the DONE line: "After every turn
  an independent photo editor also reviews the picture and lists the 3 things that most give it away as not a real
  photograph, with concrete fixes: apply them first. The final picture is the turn the editor rates most realistic."
- Judge `mode: canvas` (`harness/core/judge.py`, `SYSTEM_CANVAS`): the scene judge prompt with only these changes —
  "a Blender scene script (helpers …) rendered with path tracing and developed like a camera" → "a JavaScript program
  that draws on an HTML Canvas 2D (paths, gradients, transforms, compositing, filters, pixel operations); every turn
  paints on top of the previous result"; "3D render / CGI" → "drawing, illustration, 3D render or CGI"; "script" →
  "program", "call or line" → "block or line"; the 3D fix limits (`FIX_LIMITS`) → canvas fix limits
  (`FIX_LIMITS_CANVAS`: only Canvas 2D drawing; no external files, canvas size, other libraries / WebGL). Criteria
  list, JSON format, 3-problem rule unchanged. The judge sees the last 8,000 characters of the accumulated program
  instead of the scene script. Feedback wording to the drawer is the same as for the scene judge ("the photo").
- Output: the best-scored turn (`final.png`; ties go to the later turn, as in the full harness); the last turn is kept
  as `final_last.png` and evaluated as a separate row.
- Equal-cost Canvas 2D (more turns until the cost matches) was not run: it does not fit the budget.

**Experiment 5 — no development (offline replay, `scripts/ablations/exp5_replay.py`).** For each of the 100 main
captions the final state of the full harness run (= the main table's image) is rebuilt from the logged replies: the
last python block that ran without error, then the javascript paint-over blocks accepted after it, each in its
original turn (blocks that failed or were skipped in the run are left out, as they had no effect there). Two replays
with identical renderer settings: control (development as in the run) and nodev (camera `haze: false`,
`auto_exposure: false`, i.e. no aerial haze and no ±2 EV light-meter correction; AgX, auto-wear and everything else
unchanged; a script's own exposure stands). Replay fidelity: 82/100 control replays are within a mean
abs. difference of 1/255 of the run's image (only 2 are bit-identical), 1.78/255 over all; replays with a block
error: 0. The other 18 were replayed a second time with the same settings: the two replays differ from each
other about as much as from the run, so the renders themselves are not reproducible (the replay is not missing state).
On those 18 the nodev - control difference is mostly this noise. Of the 82 reproducible images, turning development off
changes 32 by >= 1/255, 16 by >= 3 and 3 by >= 10. Only the final render is replayed: in the run the drawer and the judge
also saw developed images, so this is not a full no-development run. No API calls.

**Evaluation/build scripts (all new, under `scripts/ablations/`):** `abl_eval.py`, `exp0_picked_turn.py`,
`exp1_finishing.py`, `exp5_replay.py`, `summarize.py` (finishing + evaluation of experiments 2–5), `write_report.py`
(this file). Finished copies are cached in `harness/outputs/ablations/finished/`. `paper/` and all existing result
files were not touched.

## Spend, failures and how they were handled

- API spend (from the run logs, drawer + judge): paintover_tools $25.18, paintover_judge_noparts
  $55.73, canvas2d_judge $32.52; total $113.44. Jobs that were stopped mid-run and then
  rerun from scratch are not in the logs (8 Blender jobs + a few canvas2d_judge jobs). Their cost was not recorded; a rough estimate is
  up to ≈ $11, which would put the total at ≈ $125. The exact billed amount is on the provider's usage page. A guard stopped all runs above $140 (never triggered). Experiments 0, 1
  and 5 cost nothing.
- Blender render timeouts (600 s) when the host was overloaded (load 30–170): paintover_tools 6 timed-out turns in 5
  jobs, paintover_judge_noparts 6 in 5 jobs (the full harness's main run had 5 in 4 of its 100 jobs). The guard
  stopped each Blender run after 6 timeouts (04:01 and 04:56); both were resumed at 04:58 when the load had dropped
  to ≈ 5. Completed jobs with a timed-out turn were kept (none of their final images is blank; same treatment as in
  the main run); jobs interrupted by a stop were rerun from scratch.
- Other turns with a script or render error (the drawer saw the error and continued; final image evaluated): listed
  per job in each experiment's `results.json` (`run_stats.problems`).
- canvas2d_judge was stopped once by an operator mistake (a process-kill pattern that also matched the controlling
  shell) and resumed with a $35 cap; the interrupted jobs were rerun from scratch.
- Experiment 5: the first replay attempt hung in one paint-over step (idle node process); it was killed and the replay
  rerun with per-step timeouts. 0 replay errors in the final run.
- Tests: `tests/test_paintover.py::test_photokit_scene_builds_fast_and_renders` failed its `script_s < 15` timing
  assert under load and passes on a quiet host. `tests/test_photo.py::test_canvas2d_baseline_reproduces_recorded_run`
  fails for one recorded pilot log (`outputs/canvas2d/astra-6.2/n03394916_28113`): in that recording turn 5 hit the
  10 s canvas time limit under load, and the replay now runs it successfully, so the images cannot match. The
  canvas2d code is unchanged. That first run used `-x` (stop at the first failure), so the remaining tests were not
  run then; a run without `-x` was started afterwards and its result is not included here.

## A defect found in the full harness (not fixed)

`PaintoverSession` has no `current_raw_png()`, so the judge's best entry has no raw image and `final_raw.png` is
written from the **last** turn's composite, while `final.png` (the developed preview) is the judge-picked turn. The
main table finishes `final_raw.png`, so its "Ours" rows are the last turn, not the judge-picked turn, for 24/100
(astra-6.2) and 25/100 (sol-6.2) images (the other images are identical because the picked turn and the last turn
produce the same scene). The same holds for `paintover_judge_noparts`. The picked-turn images can be rebuilt exactly
from the per-turn `turn_<k>_raw.png` files; the table above shows that using them changes neither CMMD nor
KD-DINOv2 significantly for either drawer. Fixing it would change a frozen default, so it was left as is.

## Conclusions

1. **Finishing is a large part of every number, and it does not change the KD-DINOv2 ranking.** Every finishing step
   improves CMMD and KD-DINOv2 significantly for all three methods. For Ours, auto-levels and JPEG each lower CMMD by
   about 0.4; JPEG accounts for almost all of the KD-DINOv2 gain. Against Canvas 2D, Ours is significantly better on
   KD-DINOv2 under every setting (Δ −0.42 to −0.48). On CMMD, Ours is significantly worse with no finishing (+0.35),
   level with Canvas 2D with one step only (n.s.) and significantly better only with both (−0.14). Against Raw Blender,
   Ours is significantly better on both metrics under every setting. The unfinished 3D renders are dim in the highlights
   (white point 0.78–0.81 vs 0.93 for real photos), which is what auto-levels corrects. So the CMMD advantage over
   Canvas 2D holds only with finishing, which every method gets alike.
2. **The judge: no significant effect shown (n=50), and the point estimates are mixed.** Without it CMMD (-0.023), KID
   and Color KD are nominally better, KD-DINOv2 (+0.053) and Realism nominally worse, all n.s. It costs $0.50 instead of
   $1.11 per image and stops earlier (4.4 vs 5.9 turns). FD-DINOv2 is starred, but see the caveat above.
3. **The parts and scene kit: no effect shown (n=50).** CMMD -0.025, KD-DINOv2 +0.021, both n.s., same cost. Coverage is
   starred in one of the two comparisons only (caveat above).
4. **Canvas 2D + judge vs Canvas 2D: no significant gain on CMMD (-0.038) or KD-DINOv2 (-0.060)**; Color KD better. The
   full harness is significantly better than Canvas 2D + judge on KD-DINOv2 (by 0.39) but not on CMMD (0.061, n.s.).
   At n=50 the full harness vs plain Canvas 2D is also n.s. on CMMD (-0.099 [-0.206, +0.005]); it is significant at n=100.
5. **Development in the final render: no significant effect on CMMD (-0.014) or KD-DINOv2 (+0.007), n=100**; Color KD is
   significantly worse without it (+0.110). The finishing's auto-levels may hide part of the exposure effect (not tested).
6. **Overall:** no single component tested here has a demonstrated effect on CMMD or KD-DINOv2. "Not significant" is not
   "no effect": the n=50 half-widths are about 0.07 on both metrics for the judge and parts comparisons, and components
   may compensate for each other. Where the lead over Raw Blender comes from (base photokit, staged prompt, paint-over)
   was NOT tested. Ours was also run once per caption, so run-to-run variation of the drawer is not in the intervals.
