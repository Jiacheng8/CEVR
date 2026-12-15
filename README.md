# The Realism Gap Is a Harness Gap: Photographic Scene Generation with Coding Agents

Code for the paper. A coding agent (a frontier LLM) gets a caption of a real photograph and writes code that renders
an image of it. It sees each render and revises over up to 6 turns. No generative image model, no external images or
assets: every pixel comes from the agent's code.

The paper compares three harnesses with the same agent, captions, turn limit and output size (512×512):

| Harness (paper name) | `--harness` | What the agent writes |
|---|---|---|
| Canvas 2D | `canvas2d` | JavaScript on an HTML Canvas 2D |
| Raw Blender | `blender_plain` | A plain Blender Python script, rendered with Cycles |
| **Ours** | `paintover_judge_tools` | A Blender scene built from textured, true-scale parts and scene kits (`photokit`), path traced and developed like a camera exposure, with optional Canvas 2D paint-over. After every render an independent judge model returns code-level fixes. |

The judge (`core/judge.py`) is a general VLM called through the API (`sol-6.2` in the paper). It sees only the caption,
the scene code and the render, never the source photograph or anything derived from it. The harness itself uses no
evaluation model or feature extractor.

## Layout

```
harness/                 drawing runs
  run.py                 (harness × model × image) jobs: concurrency, retries, resume, budget guard
  config.yaml            harnesses, models, renderer and camera settings (everything the runs used)
  core/                  conversation loop, prompts, judge, final-image finishing
  models/                OpenAI / Anthropic / OpenAI-compatible adapters, offline mock
  renderers/canvas2d.py  sandboxed Node Canvas 2D renderer (renderers/canvas/)
  renderers/paintover/   Blender renderer: photokit helpers, scene kits, parts, camera development, paint-over
  prompts/               system prompts and user-message templates
  tests/                 offline tests (mock model)
evaluation/              distribution metrics against the real reference photos (CMMD, KID, KD-DINOv2, ...)
data/scene10/            the scene10 test set: image lists and captions (images come from ImageNet-1k)
scripts/                 build the evaluation sets, the main-table metric battery, the ablations
results/                 the paper's main table and ablation tables
```

## Setup

Requirements: Linux, Python 3.12, Node.js 20, [Blender 4.5 LTS](https://www.blender.org/download/lts/),
[bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`, sandboxes every Blender and Node render), and an
NVIDIA GPU (Cycles with OptiX; CPU works but is slow; the evaluation also uses the GPU).

```bash
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
(cd harness/renderers/canvas && npm ci)            # @napi-rs/canvas for the Canvas 2D renderer
cp harness/.env.example harness/.env               # then fill in OPENAI_API_KEY / ANTHROPIC_API_KEY
export IMAGENET_ROOT=/path/to/imagenet1k           # the directory that contains train/ (evaluation only)
```

Edit `harness/config.yaml` → `renderers.paintover`:

- `blender_bin`: the Blender executable.
- `gpu`: the CUDA device used for rendering.
- `kernel_cache` (optional): fill it once with `renderers/paintover/prewarm_cache.py` so sandboxed renders do not
  recompile OptiX kernels. The command is in that file.

Run the offline tests (no API calls; the Blender tests are skipped if Blender or bwrap is missing):

```bash
cd harness && python -m pytest
```

## Data

`data/scene10/` has 10 scene-like ImageNet-1k classes: alp, lakeside, church, suspension bridge, barn, garbage
truck, container ship, airliner, greenhouse and water tower.

- `sources.json`: 20 test images per class. The paper uses the first 10 per class (100 captions, `--per-class 10`).
- `captions.jsonl`: one caption per source image, written by `data/scene10/scripts/make_captions.py` from `data/scene10/prompts.md`.
- `reference.json`: the other 12,790 training images of these classes. This is the real-photo distribution the
  metrics compare against.

Image paths are relative to `$IMAGENET_ROOT` (standard `train/<wnid>/<file>` layout). The images are not included.
The harness never reads them; only the evaluation does.

## Running

API runs cost money. Every run has a budget cap (`budget_usd` in the config, or `--budget-usd`): once the cap is
reached, no new image starts. Use `--dry-run` to see the job plan first.

```bash
cd harness
python run.py --dry-run --harness all --model astra-6.2 --per-class 10
python run.py --harness canvas2d blender_plain paintover_judge_tools --model astra-6.2 \
    --per-class 10 --tag scene10 --budget-usd 50
```

Outputs go to `harness/outputs/<harness>__<tag>/<model>/<image_id>/`:

- `turn_<k>.png` for every turn.
- `final.png`: the final image (for Ours, the judge's best-scored turn).
- `final_raw.png`: Ours only, the last turn before the preview finishing.
- `log.json`: the full conversation, code, render reports, token usage and cost.

Runs resume: complete jobs are skipped, anything else is re-run.

Drawer models in the paper (registry keys in `config.yaml`): `astra-6.2`, `sol-6.2`, `opus-5.5`, `fable-5.2`.

### One drawer end to end

```bash
scripts/s10_drawer.sh run  sol-6.2 30 60 150    # SPENDS MONEY: per-harness USD caps (canvas2d, blender_plain, ours)
scripts/s10_drawer.sh eval sol-6.2              # offline: build the evaluation sets, evaluate, rebuild the main table
```

`eval` runs three steps:

1. `scripts/build_s10.py` applies the same camera finishing (`core/finishing.camera_jpeg`: auto-levels, saturation
   ×0.9, JPEG q60) to every method. For Ours it uses `final_raw.png`, the last turn. It also writes the matching
   source photographs (the "Real photographs" row).
2. `evaluation/evaluate.py` computes CMMD, KID and KD-DINOv2 with confidence intervals.
3. `scripts/metric_battery.py` computes the 9 main-table metrics with a paired bootstrap and writes
   `harness/outputs/report/metric_battery/main_table.{md,csv}`.

The evaluation downloads its feature extractors from the Hugging Face Hub on first use (CLIP ViT-L/14-336,
DINOv2-L, clean-fid Inception and others).

### Ablations

The three ablation harnesses each differ from Ours, or from Canvas 2D, in one component:

- `paintover_tools`: no judge.
- `paintover_judge_noparts`: no parts or scene kits.
- `canvas2d_judge`: Canvas 2D plus the same judge.

They run on the first 5 captions per class (`results/ablations/caption_ids.json`, `ids50`):

```bash
cd harness
python run.py --harness paintover_tools paintover_judge_noparts canvas2d_judge --model astra-6.2 --tag scene10 \
    --image-ids $(python -c "import json; print(' '.join(json.load(open('../results/ablations/caption_ids.json'))['ids50']))") \
    --budget-usd 120
cd .. && python scripts/ablations/summarize.py --device cuda:0 && python scripts/ablations/write_report.py
```

Experiments 0, 1 and 5 (judge-picked vs last turn, the finishing breakdown, and replaying the main run without
camera development) need no API calls. Run them with `scripts/ablations/exp0_picked_turn.py`, `exp1_finishing.py`
and `exp5_replay.py`.

## Results

`results/main_table/main_table.md` is the paper's main table: 4 drawers × 3 harnesses, n = 100 each, plus the real
photographs. `battery_<model>.md` holds every metric for each drawer. `results/ablations/summary.md` holds the
ablations.
