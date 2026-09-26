<div align="center">

# MoSDeR

### Whose Motion Is It?<br>Learning Motion-Source Attribution in Vision-Language Models

**Motion-Source Decomposition and Reasoning**

![Backbones](https://img.shields.io/badge/Backbones-Molmo2%20%7C%20NVILA%20%7C%20Qwen3--VL-2563eb)
![Training](https://img.shields.io/badge/Training-F%20%E2%86%92%20G%20%E2%86%92%20R-0891b2)
![Code](https://img.shields.io/badge/Code-PyTorch-16a34a)

[Overview](#overview) · [Method](#method) · [Installation](#installation) · [Data](#data) · [Training](#training) · [Evaluation](#evaluation)

</div>

<p align="center"><img src="assets/overview.svg" width="100%" alt="MoSDeR: bind target and context evidence, learn camera and object factors, and route them into the native decoder." /></p>

## Overview

**Visual displacement does not necessarily imply object motion.** A stationary target can move across the image when the camera moves; camera and object motion can also occur together. Video-language reasoning must distinguish these sources rather than treating every appearance change as target motion.

MoSDeR augments a frozen video-language model with query-conditioned **camera** and **object** factors. It binds temporal evidence to a target, routes source-specific representations into the native visual and language pathways, and composes the two factors non-exclusively. The same source representations support target-level motion attribution on **MoSA** and downstream video question answering on **OmniVCHall**.

This repository focuses on **the MoSDeR method**. It contains the source modules, three native backbone interfaces, F/G/R optimization, downstream soft target binding, and a compact training/evaluation entry point. Baseline implementations, historical experiments, videos, and model weights are kept outside this repository.

## Method

**1. Bind.** Pool target and surrounding-context visual tokens using the supplied target boxes on MoSA, or a question-conditioned soft router for downstream QA.

**2. Factorize.** Two temporal adapters combine features with temporal differences to construct camera-oriented and object-oriented representations. Twenty frames correspond to ten temporal units.

**3. Route.** Inject source evidence into the corresponding visual regions and into source-gated camera/object decoder LoRA branches. A shared branch aligns the language output, while bounded residual modules refine the visual evidence.

**4. Compose.** Keep camera and object motion as non-exclusive factors: neither, camera only, object only, or both. Preserve the backbone's original visual pathway and language decoder.

| Stage | Updated components | Objective |
| :--- | :--- | :--- |
| **F — factor learning** | Temporal adapters, camera/object LoRA and gates, decision biases | Source-specific margins from native answer likelihoods |
| **G — shared adaptation** | Shared LoRA | Equally weighted Camera / Object / State / Description losses |
| **R — residual refinement** | Bounded camera/object residual modules | The same four-field language objective |
| **Downstream QA** | MoSDeR parameters except decision biases | QA answer loss + source rehearsal; backbone and query router frozen |

The temporal bottleneck width is **32**, each decoder LoRA branch has rank **8** and alpha **16**, the source injection scale is **0.05**, and the residual bound is **0.10**. Physical trajectories provide offline supervision; they are not passed to the model at inference time.

## Installation

Use a separate environment for each backbone: their native model implementations require different Transformers versions. The table below records the versions used by the archived runs; the loader checks these versions.

| Backbone | PyTorch | Transformers | PEFT |
| :--- | :--- | :--- | :--- |
| Molmo2-O-7B | `2.8.0+cu128` | `4.57.1` | `0.15.2` |
| NVILA-Lite-8B | `2.8.0+cu128` | `4.46.3` | `0.15.2` |
| Qwen3-VL-8B-Instruct | `2.8.0+cu128` | `5.13.0` | `0.18.1` |

For example, for Molmo2 (Python 3.12):

```bash
git clone https://github.com/5vb76/Motion-Source.git
cd Motion-Source
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.1 peft==0.15.2 accelerate pillow numpy einops sentencepiece
python -m pip install -e . --no-deps
```

For Qwen3, use its versions from the table and install `qwen-vl-utils`. NVILA also needs the compatible native `llava` implementation. The archived interface used the [4D-RGPT repository](https://github.com/NVlabs/4D-RGPT) at commit `7de3e4cdf80218cfddbb4f7555a1c7700ae8db56`, with **geometry injection and distillation disabled**. Only its native NVILA implementation is used by MoSDeR. Follow that checkout's installation requirements in a separate environment, retaining the versions above.

Set only the paths needed for the chosen backbone **before starting Python**:

```bash
export MOSDER_MOLMO2_MODEL=/path/to/Molmo2-O-7B
export MOSDER_NVILA_MODEL=/path/to/NVILA-Lite-8B
export MOSDER_QWEN3_MODEL=/path/to/Qwen3-VL-8B-Instruct
export MOSDER_NVILA_CODE=/path/to/4D-RGPT
```

The loader uses local model files and does not download weights automatically. Optional backbone packages are loaded only when that backbone is selected. No server addresses or credentials are required by this package.

## Data

MoSA contains **5,000 training, 1,200 validation, and 1,200 test samples**, drawn from ADT-LiteOffice, AV2, HOT3D, and TACO. Each sample identifies a target and its camera/object motion state. In mixed-QA evaluation, each video receives one assigned question: camera motion, object motion, or joint four-state selection.

The portable loader consumes a JSONL manifest and predecoded `.npz` clips. Each clip stores `rgb`, a `uint8` array of shape `[20, H, W, 3]`. Preserve the source frame order and sampling timestamps when preparing clips. A manifest row has:

```json
{
  "case_id": "unique-sample-id",
  "source": "ADT-LiteOffice",
  "rgb_path": "clips/unique-sample-id.npz",
  "timestamps_ns": [0, 50000000],
  "boxes_xyxy": [[10, 20, 100, 120], [12, 20, 102, 120]],
  "state": "camera_only",
  "question": {"type": "camera", "ask_moving": true},
  "answer": "yes"
}
```

The timestamp and box lists above are abbreviated for readability: **both must contain exactly 20 entries**. Boxes use pixel-space `xyxy` coordinates. `state` is supervision; `question` and `answer` are required for mixed-QA evaluation only. None of these labels is inserted into the generation request.

For joint questions, use `{"type": "joint", "options": {"A": "neither", "B": "camera_only", "C": "object_only", "D": "both"}}` and the corresponding reference letter. Preserve each sample's actual option order.

[`manifests/training_order.json`](manifests/training_order.json) stores the original per-stage training draws as stable sample IDs. These are **weighted draws with replacement**, not a permutation of all training examples. Keep the original IDs when exporting clips. Raw dataset downloads and the full migration archive are not included in this code repository.

## Training

The provided configuration uses one **5,000-draw** epoch per stage, gradient accumulation of **8**, and **625 optimizer updates per stage**. Optimizer settings remain in [`mosder/models/training.py`](mosder/models/training.py); scheduling uses 5% warmup and cosine decay to 0.1 times the starting learning rate.

```bash
bash scripts/train.sh \
  --config configs/molmo2.json \
  --manifest /path/to/mosa/train.jsonl \
  --data-root /path/to/mosa \
  --output outputs/molmo2
```

Replace the config with `configs/nvila.json` or `configs/qwen3.json` for the other families. Use `--stop-after-updates N` to save and stop at a global update boundary, then resume without that flag. The entry point records each update in `training.jsonl`, saves a resumable `latest.pt` every **25 updates**, and saves method-only `F.pt`, `G.pt`, and `R.pt` stage endpoints. It does not automatically select checkpoints using test data or start evaluation.

```bash
# Resume with the same config, manifest, and output directory.
bash scripts/train.sh \
  --config configs/molmo2.json \
  --manifest /path/to/mosa/train.jsonl \
  --data-root /path/to/mosa \
  --output outputs/molmo2 --resume
```

The downstream implementation is in [`mosder/downstream`](mosder/downstream): question-conditioned target binding for the three families, checkpoint loading, and QA/source-rehearsal updates. The native backbone and separately trained query router stay frozen.

```python
from mosder.backbones.native import load_local_backend
from mosder.downstream.checkpoint import load_downstream_backend
from mosder.downstream.soft_query_backend import VideoQuery20Request

backend = load_downstream_backend(
    load_local_backend("molmo2_o_7b"),
    "/path/to/downstream/FINAL.pt",  # method_state + router_state
)
# frames: 20 RGB arrays; timestamps_ns: 20 increasing integers.
request = VideoQuery20Request(
    frames=frames, timestamps_ns=timestamps_ns,
    prompt=question_with_options, question_stem=question_without_options,
)
answer = backend.generate(request, max_new_tokens=32).text
backend.close()
```

For downstream training, `configure_qa_update` in `mosder.downstream.training` returns the trainable method parameters. `qa_rehearsal_step` performs one update with eight `(VideoQuery20Request, answer)` QA pairs and two `(RGB20Request, state)` source pairs, using a source-rehearsal weight of 0.25. Source boxes are used only during rehearsal. Preserve OmniVCHall's question text, options, reference answers, and data split.

## Evaluation

MoSA generation uses the source instruction:

> Analyze the motion source in this 20-frame video for the queried target specified by the oracle box track. Distinguish camera motion from target-object motion. Respond using exactly four lines: Camera, Object, State, Description.

A canonical output is:

```text
Camera: moving
Object: static
State: camera_only
Description: the camera moves while the queried target remains stationary.
```

The parser checks consistency of the two source labels and the state. A deterministic readout then maps the **predicted** state to the sample's yes/no answer or option letter. Ground-truth labels are used only for scoring; invalid outputs remain in the denominator.

```bash
bash scripts/evaluate.sh \
  --config configs/molmo2.json \
  --checkpoint outputs/molmo2/R.pt \
  --manifest /path/to/mosa/val.jsonl \
  --data-root /path/to/mosa \
  --output outputs/molmo2_val
```

Outputs are `predictions.jsonl` and `metrics.json`: pooled mixed-QA accuracy, accuracy by source dataset, by true motion state, by question type, source macro-average, and parse failures. **Mixed-QA accuracy grouped by state is not four-state exact-match accuracy.** Use a separate output directory and the test manifest for final held-out evaluation.

The public checkpoint loader preserves the existing method-parameter names and validates tensor names, shapes, dtypes, and finiteness before loading. It accepts `method_parameter_state` checkpoints; videos and weights are not committed to Git.

## Code map

```text
mosder/
  models/       Source adapters, visual injection, TriLoRA, losses and stage ownership
  backbones/    Native Molmo2, NVILA and Qwen3 video-language interfaces
  train/        Exact Stage-F backward, gradient accumulation, scheduling and checkpoints
  downstream/   Question-conditioned soft binding and QA adaptation
  data.py       Portable RGB20 manifest loader
  evaluation.py Prediction-only QA mapping and metric aggregation
  cli.py        Training and evaluation entry points
configs/        Backbone run configurations
manifests/      Recorded MoSA training sample order
scripts/        Short launch commands
assets/         Method overview
tests/         CPU regression tests
```

## Development checks

```bash
python -m pip install pytest ruff
python -m pytest -q
python -m ruff check mosder tests
python -m mosder.cli --help
```

The CPU tests check branch separation, stage-specific parameter updates, source-region injection, bounded residual gradients, answer readout, and sampler resume behavior. GPU validation on **Molmo2-O-7B / RTX PRO 6000 Blackwell** additionally covers:

- Two real optimizer updates in each of F, G, and R.
- Pause/resume with bit-exact method tensors, optimizer, scheduler, sampler, and RNG states compared with uninterrupted training.
- Existing R checkpoint loading and four real RGB20 examples covering all four data sources and motion states.
- Downstream generation and an eight-QA / two-source rehearsal update, with the backbone and query router unchanged.

See [`tests/validation.json`](tests/validation.json) for the validation record. These are functional checks, not new benchmark scores or a full training rerun. NVILA and Qwen3 interfaces are included; this GPU validation covers Molmo2 only.

## Acknowledgements

We build on the native interfaces of [Molmo2](https://github.com/allenai/molmo2), [VILA / NVILA](https://github.com/NVlabs/VILA), and [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL). Downstream evaluation uses [OmniVCHall](https://github.com/BMRETURN/OmniVCHall). Repository organization was informed by [Video-LLaVA](https://github.com/PKU-YuanGroup/Video-LLaVA). Third-party models, code, and datasets retain their respective licenses and access conditions.
