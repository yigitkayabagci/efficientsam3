"""Run manual-selection tracking from the command line.

Uses the SAM2-style ``Sam3TrackerBackend`` -- no text encoder, no detector
transformer. Lightest pipeline for click/box-only tracking on Orin AGX.

Three ways to specify the selection:

    1. **Interactive** (default when no ``--box``/``--point`` given): opens a
       window on the seed frame so you can drag a box / click points with the
       mouse. Requires opencv-python (not the -headless build).
    2. ``--box x1,y1,x2,y2`` -- pixel coords in the seed frame.
    3. ``--point x,y[,label]`` (repeatable) -- positive/negative clicks.

You can mix #2 and #3. ``--interactive`` forces interactive mode even when
flags are supplied (the flags pre-populate the window).
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from ._common import (
    add_edge_config_args,
    add_fps_args,
    build_backend,
    edge_config_from_args,
    report_fps,
    resolve_output_fps,
)
from ..manual_tracker import ManualTracker
from ..pipeline import TrackingPipeline
from ..prompts import BoxPrompt, ManualSelection, PointPrompt
from ..video_io import VideoReader, VideoWriter


def _parse_box(value: str) -> BoxPrompt:
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "expected --box as 'x1,y1,x2,y2'"
        )
    x1, y1, x2, y2 = (float(p) for p in parts)
    return BoxPrompt(x1=x1, y1=y1, x2=x2, y2=y2)


def _parse_point(value: str) -> PointPrompt:
    parts = [p.strip() for p in value.split(",")]
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError(
            "expected --point as 'x,y' or 'x,y,label'"
        )
    x = float(parts[0])
    y = float(parts[1])
    label = int(parts[2]) if len(parts) == 3 else 1
    return PointPrompt(x=x, y=y, label=label)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EfficientSAM3 manual-selection video tracker (edge devices)."
    )
    parser.add_argument("--video", required=True, help="Path to .mp4 or frame directory.")
    parser.add_argument(
        "--output",
        required=True,
        help="Output annotated video path (.mp4) or directory for PNG frames.",
    )
    parser.add_argument(
        "--box",
        type=_parse_box,
        default=None,
        help="Bounding box on the seed frame as 'x1,y1,x2,y2' in pixels.",
    )
    parser.add_argument(
        "--point",
        type=_parse_point,
        action="append",
        default=[],
        help="Point on the seed frame as 'x,y' or 'x,y,label' (label=1 positive, 0 negative). Repeatable.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open a GUI window on the seed frame for mouse-driven selection. "
             "Auto-enabled when no --box and no --point is provided.",
    )
    parser.add_argument(
        "--seed-frame",
        type=int,
        default=0,
        help="Frame index to anchor the selection on (default: 0).",
    )
    parser.add_argument(
        "--obj-id",
        type=int,
        default=0,
        help="Object id assigned to this selection (default: 0; ignored in interactive mode).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Mask overlay transparency (default: 0.5).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated frames live as they propagate (requires opencv-python, not -headless).",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Skip writing the annotated video and just print per-frame summaries.",
    )
    add_edge_config_args(parser)
    add_fps_args(parser)
    return parser


def _interactive_select(
    reader: VideoReader,
    args: argparse.Namespace,
) -> Optional[List[ManualSelection]]:
    """Open the seed frame and let the user draw on it. Returns selections."""
    from ..interactive import InteractiveSelector

    frame = reader.read_frame(args.seed_frame)
    selector = InteractiveSelector(initial_obj_id=args.obj_id)

    # Pre-populate from CLI flags (so --box plus interactive works).
    if args.box is not None:
        selector.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, int(args.box.x1), int(args.box.y1))
        selector.feed_event(InteractiveSelector.EVENT_LBUTTONUP, int(args.box.x2), int(args.box.y2))
    for p in args.point:
        if p.label == 1:
            selector.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, int(p.x), int(p.y))
            selector.feed_event(InteractiveSelector.EVENT_LBUTTONUP, int(p.x), int(p.y))
        else:
            selector.feed_event(InteractiveSelector.EVENT_RBUTTONDOWN, int(p.x), int(p.y))

    try:
        selections = selector.select(frame)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return None
    return selections


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config = edge_config_from_args(args)
    reader = VideoReader(args.video, frame_stride=config.frame_stride)

    has_cli_selection = args.box is not None or any(p.label == 1 for p in args.point)
    use_interactive = args.interactive or not has_cli_selection

    if use_interactive:
        print(f"[manual] interactive mode -- drag a box on the seed frame, then press Enter")
        selections = _interactive_select(reader, args)
        if selections is None:
            return 2
        if not selections:
            print("ERROR: no selection made (interactive cancelled).", file=sys.stderr)
            return 2
    else:
        selections = [
            ManualSelection(
                points=list(args.point),
                box=args.box,
                obj_id=args.obj_id,
            )
        ]

    backend = build_backend(args, reader=reader, mode="manual")
    tracker = ManualTracker(backend, label=f"obj{selections[0].obj_id}")

    writer = None
    if not args.no_write:
        writer = VideoWriter(
            args.output,
            width=reader.width,
            height=reader.height,
            fps=resolve_output_fps(args, reader),
        )

    pipeline = TrackingPipeline(
        tracker,
        reader,
        writer,
        alpha=args.alpha,
        live_window="ef3_track" if args.show else None,
    )

    print("[manual] backend: SAM2-style tracker (no text encoder)")
    with pipeline.session():
        seed_dets = pipeline.seed_with_selections(selections, frame_idx=args.seed_frame)
        print(f"seed detections: {len(seed_dets)} ({len(selections)} selection(s))")
        result = pipeline.run()

    print(f"tracked {result.num_objects()} object(s) across {result.num_frames()} frame(s)")
    report_fps(result, args)
    if writer is not None:
        print(f"wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
