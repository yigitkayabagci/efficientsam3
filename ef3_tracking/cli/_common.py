"""Shared helpers for the two CLI scripts."""

from __future__ import annotations

import argparse

from ..config import EdgeConfig
from ..tracker import BackendProtocol, TrackingResult


def add_edge_config_args(parser: argparse.ArgumentParser) -> None:
    """Add the common edge-config flags to ``parser``."""
    group = parser.add_argument_group("edge config")
    group.add_argument(
        "--backend",
        choices=["sam3", "mock"],
        default="sam3",
        help=(
            "Which backend to use. 'sam3' loads the real EfficientSAM3 "
            "predictor (default). 'mock' wires up a synthetic backend so the "
            "pipeline can be exercised on any laptop -- handy for verifying "
            "the CLI on an mp4 before deploying to the edge device."
        ),
    )
    group.add_argument(
        "--preset",
        choices=["orin-agx", "orin-nx", "cpu"],
        default="orin-agx",
        help="Pick a hardware preset (default: orin-agx).",
    )
    group.add_argument("--checkpoint", default=None, help="Path to the SAM3 video checkpoint.")
    group.add_argument(
        "--load-from-hf",
        action="store_true",
        help="Download the base video model from HuggingFace if --checkpoint is not given.",
    )
    group.add_argument("--bpe-path", default=None, help="Optional override for the BPE vocab file.")
    group.add_argument(
        "--backbone-type",
        default=None,
        choices=["efficientvit", "tinyvit", "vit"],
        help="Override the backbone family.",
    )
    group.add_argument(
        "--model-name", default=None, help='Model size, e.g. "b0", "b1", "21m".'
    )
    group.add_argument(
        "--text-encoder-type",
        default=None,
        help='Text encoder variant, e.g. "MobileCLIP-S0" / "MobileCLIP-S1".',
    )
    group.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="Token context length for the text encoder (used by LiteText variants).",
    )
    group.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default=None,
        help="Override the inference precision.",
    )
    group.add_argument(
        "--frame-stride",
        type=int,
        default=None,
        help="Subsample the source video; reduce GPU load on the edge.",
    )
    group.add_argument(
        "--max-resolution",
        type=int,
        default=None,
        help="Maximum input resolution (longest side).",
    )


def edge_config_from_args(args: argparse.Namespace) -> EdgeConfig:
    presets = {
        "orin-agx": EdgeConfig.for_orin_agx,
        "orin-nx": EdgeConfig.for_orin_nx,
        "cpu": EdgeConfig.for_cpu,
    }
    cfg = presets[args.preset]()
    if args.checkpoint is not None:
        cfg.checkpoint_path = args.checkpoint
    if args.load_from_hf:
        cfg.load_from_hf = True
    if args.bpe_path is not None:
        cfg.bpe_path = args.bpe_path
    if args.backbone_type is not None:
        cfg.backbone_type = args.backbone_type
    if args.model_name is not None:
        cfg.model_name = args.model_name
    if args.text_encoder_type is not None:
        cfg.text_encoder_type = args.text_encoder_type
    if args.context_length is not None:
        cfg.text_encoder_context_length = args.context_length
    if args.precision is not None:
        cfg.precision = args.precision
    if args.frame_stride is not None:
        cfg.frame_stride = args.frame_stride
    if args.max_resolution is not None:
        cfg.max_resolution = args.max_resolution
    return cfg


def build_backend(
    args: argparse.Namespace,
    reader=None,
    *,
    mode: str = "text",
) -> BackendProtocol:
    """Build the right backend for the given CLI args + tracking mode.

    Parameters
    ----------
    args : argparse.Namespace
        CLI args (must include ``backend`` from ``add_edge_config_args``).
    reader : VideoReader, optional
        Used by the mock backend to size synthetic masks; ignored by real
        backends.
    mode : {"text", "manual"}
        ``"text"``   -> ``Sam3VGBackend``      (full VG model with text encoder)
        ``"manual"`` -> ``Sam3TrackerBackend`` (SAM2-style, no text encoder)
    """
    if mode not in ("text", "manual"):
        raise ValueError(f"mode must be 'text' or 'manual', got {mode!r}")

    if args.backend == "mock":
        from ..backends.mock import MockBackend, MockTrackerBackend

        width = reader.width if reader is not None else 320
        height = reader.height if reader is not None else 240
        num_frames = reader.metadata.num_frames if reader is not None else 30
        cls = MockTrackerBackend if mode == "manual" else MockBackend
        return cls(num_frames=num_frames, width=width, height=height)

    cfg = edge_config_from_args(args)
    if mode == "manual":
        from ..backends import build_tracker_backend

        return build_tracker_backend(cfg)

    from ..backends import build_vg_backend

    return build_vg_backend(cfg)


def add_fps_args(parser: argparse.ArgumentParser) -> None:
    """Add throughput-reporting + output-fps flags to ``parser``."""
    group = parser.add_argument_group("fps / output")
    group.add_argument(
        "--output-fps",
        type=float,
        default=None,
        help=(
            "Playback FPS of the written video. Defaults to the source FPS "
            "(30 for a frame directory like frame_000000.tiff, which has no "
            "intrinsic frame rate)."
        ),
    )
    group.add_argument(
        "--fps-chart",
        default=None,
        help="Save a per-frame throughput chart (PNG) to this path.",
    )
    group.add_argument(
        "--fps-warmup",
        type=int,
        default=4,
        help=(
            "Number of leading frames eligible to be dropped from the average "
            "FPS (default: 4). The seed frame + the first couple of propagated "
            "frames are often cached and report an artificially high FPS."
        ),
    )
    group.add_argument(
        "--fps-outlier-ratio",
        type=float,
        default=1.5,
        help=(
            "A warm-up frame is excluded from the average only if its FPS "
            "exceeds this multiple of the steady-state median (default: 1.5). "
            "So a warm-up frame running at a normal rate is still counted."
        ),
    )


def resolve_output_fps(args: argparse.Namespace, reader) -> float:
    """Pick the output video's playback FPS (CLI override > source > 30)."""
    if getattr(args, "output_fps", None) is not None:
        return float(args.output_fps)
    return float(reader.metadata.fps)


def report_fps(result: TrackingResult, args: argparse.Namespace) -> None:
    """Print the steady-state average FPS and optionally write a chart."""
    if not result.frame_times:
        return

    warmup = getattr(args, "fps_warmup", 4)
    ratio = getattr(args, "fps_outlier_ratio", 1.5)
    stats = result.fps_stats(warmup=warmup, outlier_ratio=ratio)

    print(
        f"avg FPS (steady-state): {stats.average_fps:.2f} "
        f"over {stats.num_frames} frame(s) "
        f"[raw avg incl. warm-up: {stats.raw_average_fps:.2f}]"
    )
    if stats.excluded_indices:
        print(
            f"  excluded {len(stats.excluded_indices)} high-FPS warm-up "
            f"frame(s) from the average: {stats.excluded_indices}"
        )

    chart_path = getattr(args, "fps_chart", None)
    if chart_path:
        from ..fps import save_fps_chart

        path = save_fps_chart(stats, chart_path)
        print(f"wrote FPS chart: {path}")
