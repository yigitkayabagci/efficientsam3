"""End-to-end CLI tests: real mp4 in, annotated mp4 out, mock backend underneath.

These exercise the *user-visible* surface of the package: they invoke the CLI
entry points exactly the way someone would on Orin AGX, only with
``--backend mock`` so no SAM3 weights are needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ef3_tracking.cli.track_manual import main as manual_main
from ef3_tracking.cli.track_text import main as text_main


def _make_sample_mp4(path: Path, width: int = 160, height: int = 120, num_frames: int = 20) -> None:
    """Write a tiny synthetic mp4 with a moving red blob on a dark background."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height)
    )
    assert writer.isOpened(), f"failed to open writer for {path}"
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 30, dtype=np.uint8)
            cv2.circle(frame, (20 + i * 3, height // 2), 10, (80, 80, 200), -1)
            writer.write(frame)
    finally:
        writer.release()


def _read_all_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


# ---------------------------------------------------------------------------

def test_cli_text_track_full_mp4_round_trip(tmp_path: Path):
    src = tmp_path / "src.mp4"
    out = tmp_path / "tracked.mp4"
    _make_sample_mp4(src, num_frames=15)

    exit_code = text_main([
        "--video", str(src),
        "--output", str(out),
        "--prompt", "the red blob",
        "--backend", "mock",
    ])
    assert exit_code == 0
    assert out.exists() and out.stat().st_size > 0

    src_frames = _read_all_frames(src)
    out_frames = _read_all_frames(out)
    assert len(out_frames) == len(src_frames)
    # Every annotated frame must differ from the source (mask overlay).
    diffs = [np.abs(s.astype(int) - o.astype(int)).mean() for s, o in zip(src_frames, out_frames)]
    assert all(d > 1.0 for d in diffs), f"some frames had no overlay: diffs={diffs}"


def test_cli_manual_box_track_round_trip(tmp_path: Path):
    src = tmp_path / "src.mp4"
    out = tmp_path / "tracked.mp4"
    _make_sample_mp4(src, num_frames=15)

    exit_code = manual_main([
        "--video", str(src),
        "--output", str(out),
        "--box", "10,40,40,80",
        "--backend", "mock",
    ])
    assert exit_code == 0
    assert out.exists() and out.stat().st_size > 0


def test_cli_manual_points_track_round_trip(tmp_path: Path):
    src = tmp_path / "src.mp4"
    out = tmp_path / "tracked.mp4"
    _make_sample_mp4(src, num_frames=10)

    exit_code = manual_main([
        "--video", str(src),
        "--output", str(out),
        "--point", "30,60",
        "--point", "70,40,0",
        "--backend", "mock",
    ])
    assert exit_code == 0
    assert out.exists() and out.stat().st_size > 0


def test_cli_manual_writes_per_frame_pngs(tmp_path: Path):
    src = tmp_path / "src.mp4"
    out_dir = tmp_path / "frames"
    _make_sample_mp4(src, num_frames=8)

    exit_code = manual_main([
        "--video", str(src),
        "--output", str(out_dir),
        "--box", "10,40,40,80",
        "--backend", "mock",
    ])
    assert exit_code == 0
    pngs = sorted(out_dir.glob("*.png"))
    assert len(pngs) == 8


def test_cli_manual_no_args_falls_back_to_interactive_and_fails_gracefully_headless(
    tmp_path: Path, capsys
):
    """With no --box and no --point, the CLI tries to open the interactive
    window. On a headless build (no display) it must exit with a clear
    error instead of crashing.
    """
    src = tmp_path / "src.mp4"
    out = tmp_path / "tracked.mp4"
    _make_sample_mp4(src, num_frames=4)

    exit_code = manual_main([
        "--video", str(src),
        "--output", str(out),
        "--backend", "mock",
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    # The error message should mention either the missing GUI or how to bypass it.
    err_lower = captured.err.lower()
    assert "gui" in err_lower or "headless" in err_lower or "display" in err_lower or "box" in err_lower


def test_cli_text_requires_prompt(tmp_path: Path):
    src = tmp_path / "src.mp4"
    out = tmp_path / "tracked.mp4"
    _make_sample_mp4(src, num_frames=4)

    # argparse's `required=True` exits with code 2.
    with pytest.raises(SystemExit) as exc:
        text_main([
            "--video", str(src),
            "--output", str(out),
            "--backend", "mock",
        ])
    assert exc.value.code == 2


def test_cli_manual_no_write_skips_output(tmp_path: Path):
    src = tmp_path / "src.mp4"
    out = tmp_path / "should_not_exist.mp4"
    _make_sample_mp4(src, num_frames=6)

    exit_code = manual_main([
        "--video", str(src),
        "--output", str(out),
        "--box", "10,40,40,80",
        "--no-write",
        "--backend", "mock",
    ])
    assert exit_code == 0
    # The pipeline still ran but no output was produced.
    assert not out.exists()


def test_cli_text_mid_video_seed_runs(tmp_path: Path):
    src = tmp_path / "src.mp4"
    out = tmp_path / "tracked.mp4"
    _make_sample_mp4(src, num_frames=20)

    exit_code = text_main([
        "--video", str(src),
        "--output", str(out),
        "--prompt", "blob",
        "--seed-frame", "5",
        "--backend", "mock",
    ])
    assert exit_code == 0


def test_cli_frame_stride_subsamples_output(tmp_path: Path):
    src = tmp_path / "src.mp4"
    out_dir = tmp_path / "frames"
    _make_sample_mp4(src, num_frames=12)

    exit_code = manual_main([
        "--video", str(src),
        "--output", str(out_dir),
        "--box", "10,40,40,80",
        "--frame-stride", "3",
        "--backend", "mock",
    ])
    assert exit_code == 0
    # Reader iterates frames [0, 3, 6, 9] -> 4 PNG outputs.
    pngs = sorted(out_dir.glob("*.png"))
    assert len(pngs) == 4
