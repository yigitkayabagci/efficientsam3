# ef3_tracking -- EfficientSAM3 video tracking on edge devices

A small, modular wrapper around EfficientSAM3 that targets edge GPUs (NVIDIA
Jetson Orin AGX / Orin NX) but also runs fine on a desktop CUDA box or CPU.

It exposes **two genuinely separate pipelines**, each with its own real
backend so the parameter count actually differs:

| Pipeline | Tracker class | Backend class | Backbone(s) loaded | Use when |
|----------|---------------|---------------|---------------------|----------|
| **Manual (SAM2-style)** | `ManualTracker` | `Sam3TrackerBackend` | Vision backbone + tracker memory + SAM mask decoder. **No text encoder, no detector transformer.** | The user picks the object with clicks/boxes on frame 0. Lightest path on Orin. |
| **Text grounding (VG)** | `TextTracker`   | `Sam3VGBackend`      | Vision backbone + MobileCLIP-S0 text encoder + detector transformer + segmentation head + tracker memory. | "Track the red car." Natural-language grounding then propagation. |

So if you only need SAM2-style manual tracking, the MobileCLIP text encoder
(~13M params) and the detector transformer (~tens of MB) are never loaded.

Both modes share the same:

* `VideoReader` / `VideoWriter` (MP4 *or* JPEG-frame directory),
* `TrackingPipeline` that wires source -> tracker -> writer,
* annotated-frame renderer (`annotate_frame`),
* edge-device knobs (`EdgeConfig` and its `for_orin_agx()` / `for_orin_nx()` /
  `for_cpu()` presets).

## Install

The base SAM3 stack is the only hard requirement. From the repo root:

```bash
pip install -e .
pip install -e sam3            # the upstream SAM3 package
pip install opencv-python-headless numpy Pillow pytest
pip install matplotlib         # only needed for --fps-chart
```

On Jetson Orin AGX use the JetPack-bundled CUDA + cuDNN; install PyTorch via
the NVIDIA-provided wheel that matches your JetPack version.

## Direct video input

Both CLIs accept either an **MP4** (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`) or
a directory of image frames as `--video`. Frame directories may contain
**JPEG, PNG, TIFF or BMP** images. SAM3 itself supports the same set
(`sam3/sam3/model/io_utils.py`), so the predictor reads the video natively
-- you don't need to pre-extract frames.

### Frame-sequence input (e.g. `frame_000000.tiff`)

Point `--video` at a directory of numbered frames:

```
frames/
  frame_000000.tiff
  frame_000001.tiff
  frame_000002.tiff
  ...
```

Frames are ordered by the **trailing number** in the filename, so any prefix
(`frame_`, `img-`, ...) works and zero-padding is optional -- `frame_9.tiff`
still sorts before `frame_10.tiff`. A frame directory has no intrinsic frame
rate, so the output video defaults to 30 FPS; override it with `--output-fps`.

```bash
python -m ef3_tracking.cli.track_text \
    --video frames/ \
    --output tracked.mp4 \
    --output-fps 30 \
    --prompt "the red car" \
    --preset orin-agx
```

To dry-run the pipeline on a real mp4 *without* downloading SAM3 weights, pass
`--backend mock` -- it routes every call through a synthetic backend, so you
get an annotated mp4 you can inspect before deploying to the edge device:

```bash
python -m ef3_tracking.cli.track_text \
    --video sample.mp4 --output out.mp4 --prompt "the red car" --backend mock
```

## FPS measurement & chart

Every run prints the **steady-state average FPS** and can save a per-frame
throughput chart:

```bash
python -m ef3_tracking.cli.track_text \
    --video frames/ --output tracked.mp4 --prompt "the red car" \
    --fps-chart throughput.png
```

```
avg FPS (steady-state): 21.83 over 300 frame(s) [raw avg incl. warm-up: 28.71]
  excluded 3 high-FPS warm-up frame(s) from the average: [0, 1, 2]
wrote FPS chart: throughput.png
```

Why the two numbers? With SAM3 the seed frame and the couple of frames right
after it are often already computed during seeding, so the first few
`propagate()` calls return almost instantly and report an **artificially high
FPS**. Those leading frames are dropped from the average so it reflects real
steady-state throughput. The exclusion is conditional, controlled by two flags:

| Flag | Default | Meaning |
| ---- | ------- | ------- |
| `--fps-warmup` | `4` | How many *leading* frames are *eligible* to be dropped. `0` disables warm-up handling. |
| `--fps-outlier-ratio` | `1.5` | A leading frame is dropped **only** if its FPS exceeds this multiple of the steady-state median -- so a warm-up frame running at a normal rate is still counted. |

In the chart, counted frames are blue dots, excluded warm-up frames are red
`x` markers, and the dashed green line is the reported average. The same data
is available programmatically:

```python
result = pipeline.run()
stats = result.fps_stats(warmup=4, outlier_ratio=1.5)
print(stats.average_fps, stats.excluded_indices)
```

## Quick start -- text prompt

```bash
python -m ef3_tracking.cli.track_text \
    --video sample.mp4 \
    --output tracked.mp4 \
    --prompt "the red car" \
    --preset orin-agx
```

Or from Python:

```python
from ef3_tracking import EdgeConfig, TextTracker, TrackingPipeline, VideoReader, VideoWriter
from ef3_tracking.backends import build_vg_backend

cfg = EdgeConfig.for_orin_agx()
backend = build_vg_backend(cfg)   # loads MobileCLIP-S0 text encoder + detector

reader = VideoReader("sample.mp4")
writer = VideoWriter("tracked.mp4", width=reader.width, height=reader.height, fps=reader.metadata.fps)

tracker = TextTracker(backend)
pipeline = TrackingPipeline(tracker, reader, writer)
with pipeline.session():
    pipeline.seed_with_text("the red car")
    result = pipeline.run()

print(f"tracked {result.num_objects()} object(s) across {result.num_frames()} frames")
```

## Quick start -- manual selection

**On a monitor-attached Orin (the common case):** run without ``--box`` and
without ``--point`` -- a GUI window opens on the seed frame; drag a box
with the mouse (or left-click for positive points, right-click for
negative), press Enter to start tracking. Add ``--show`` to watch the
mask propagate live in a second window.

```bash
python -m ef3_tracking.cli.track_manual \
    --video sample.mp4 \
    --output tracked.mp4 \
    --show \
    --preset orin-agx
```

Mouse + key bindings inside the GUI:

| Action            | Effect                                           |
| ----------------- | ------------------------------------------------ |
| Left-click + drag | Draw a bounding box                              |
| Left-click        | Positive point (inside the object)               |
| Right-click       | Negative point (background)                      |
| `r`               | Reset the current selection                      |
| `b`               | Clear just the box (keep points)                 |
| `u`               | Undo the last point                              |
| `n`               | Commit current object, start a new one           |
| `Enter` / `Space` | Confirm + start tracking                         |
| `q` / `Esc`       | Cancel                                           |

**Headless / scripted use:** pass the prompt on the command line:

```bash
# Bounding box (pixel coords)
python -m ef3_tracking.cli.track_manual \
    --video sample.mp4 \
    --output tracked.mp4 \
    --box 320,240,640,540 \
    --preset orin-agx
```

```bash
# Or one or more clicks (label=1 positive, label=0 negative)
python -m ef3_tracking.cli.track_manual \
    --video sample.mp4 \
    --output tracked.mp4 \
    --point 470,395 \
    --point 600,260,0
```

Python equivalent:

```python
from ef3_tracking import EdgeConfig, ManualTracker, TrackingPipeline, VideoReader, VideoWriter
from ef3_tracking.backends import build_tracker_backend     # no text encoder
from ef3_tracking.manual_tracker import make_box_selection

cfg = EdgeConfig.for_orin_agx()
backend = build_tracker_backend(cfg)   # SAM2-style; text encoder freed after load

reader = VideoReader("sample.mp4")
writer = VideoWriter("tracked.mp4", width=reader.width, height=reader.height, fps=reader.metadata.fps)

tracker = ManualTracker(backend, label="car")
pipeline = TrackingPipeline(tracker, reader, writer)
with pipeline.session():
    pipeline.seed_with_selections([make_box_selection(320, 240, 640, 540)])
    result = pipeline.run()
```

## Architecture

```
ef3_tracking/
├── config.py            EdgeConfig + presets (Orin AGX / NX / CPU)
├── prompts.py           PointPrompt, BoxPrompt, ManualSelection, TextPrompt
├── video_io.py          VideoReader / VideoWriter (mp4 + frame-dir)
├── visualization.py     mask overlay, bbox drawing, palette
├── tracker.py           BaseTracker + BackendProtocol + TrackingResult
├── manual_tracker.py    ManualTracker
├── text_tracker.py      TextTracker
├── pipeline.py          TrackingPipeline
├── backends/
│   ├── mock.py            MockBackend + MockTrackerBackend (tests / demo)
│   ├── sam3_backend.py    Sam3VGBackend   - text-capable VG pipeline
│   └── tracker_backend.py Sam3TrackerBackend - SAM2-style, no text encoder
├── cli/
│   ├── track_manual.py  python -m ef3_tracking.cli.track_manual ...
│   └── track_text.py    python -m ef3_tracking.cli.track_text ...
├── demo.py              Offline pipeline demo (mock backend, no weights)
└── tests/               95 pytest cases (no GPU / no model weights needed)
```

Everything talks to the predictor through the small `BackendProtocol` in
`tracker.py`. The real backend is in `backends/sam3_backend.py` and only
imports the SAM3 stack when `build_edge_backend()` is actually called, so the
package can be used (and tested) on machines without `timm`, MobileCLIP, etc.

## Edge-device notes

`EdgeConfig.for_orin_agx()` defaults to:

| Knob                 | Value           | Reason |
| -------------------- | --------------- | ------ |
| `backbone_type`      | `efficientvit`  | Cheapest vision encoder shipped in the repo. |
| `model_name`         | `b0`            | Smallest EfficientViT variant. |
| `text_encoder_type`  | `MobileCLIP-S0` | LiteText student encoder; ctx=16 for short prompts. |
| `precision`          | `fp16`          | Half precision on Ampere/Orin. |
| `frame_stride`       | `1`             | No subsampling; bump to 2 if you saturate the GPU. |
| `max_resolution`     | `720`           | 720p inputs comfortably fit on Orin AGX 32GB. |

`for_orin_nx()` tightens the same knobs (smaller resolution, frame_stride=2,
max_num_objects=4); `for_cpu()` falls back to fp32 + CPU for debugging.

Override anything you like:

```python
cfg = EdgeConfig.for_orin_agx()
cfg.frame_stride = 2
cfg.checkpoint_path = "/path/to/efficient_sam3_efficientvit_b0.pt"
cfg.load_from_hf = False
```

## Testing

The tests use a `MockBackend` that synthesises masks deterministically, so they
run in ~1.3s without GPU or model weights:

```bash
pytest ef3_tracking/tests/ -v
```

Or run the offline pipeline demo (writes annotated MP4s to `--out`):

```bash
python -m ef3_tracking.demo --out /tmp/demo_out
```
