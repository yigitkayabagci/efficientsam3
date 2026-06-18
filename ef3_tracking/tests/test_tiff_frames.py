"""Tests for TIFF frame-directory input (e.g. frame_000000.tiff sequences)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from ef3_tracking.video_io import VideoReader


def _write_tiff_frames(target: Path, frames: List[np.ndarray], prefix: str = "frame_") -> Path:
    target.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        Image.fromarray(frame).save(target / f"{prefix}{i:06d}.tiff")
    return target


def test_reads_prefixed_tiff_sequence(tmp_path: Path, synthetic_frames):
    target = _write_tiff_frames(tmp_path / "frames", synthetic_frames)
    reader = VideoReader(target)

    assert reader.metadata.num_frames == len(synthetic_frames)
    assert reader.width == 80 and reader.height == 64

    frames = list(reader)
    assert [i for i, _ in frames] == list(range(len(synthetic_frames)))
    assert frames[0][1].shape == (64, 80, 3)
    assert frames[0][1].dtype == np.uint8


def test_tiff_frames_sorted_numerically_not_lexically(tmp_path: Path, synthetic_frames):
    # 12 frames means frame_000010 must come AFTER frame_000009, and a naive
    # lexical sort of unpadded numbers would break -- verify natural order.
    target = tmp_path / "frames"
    target.mkdir()
    # Deliberately write with mixed padding to stress the trailing-number parse.
    names = ["frame_9.tiff", "frame_10.tiff", "frame_1.tiff", "frame_100.tiff", "frame_2.tiff"]
    for name in names:
        Image.fromarray(synthetic_frames[0]).save(target / name)

    reader = VideoReader(target)
    ordered = [p.name for p in reader._frame_paths]
    assert ordered == ["frame_1.tiff", "frame_2.tiff", "frame_9.tiff", "frame_10.tiff", "frame_100.tiff"]


def test_tif_extension_also_supported(tmp_path: Path, synthetic_frames):
    target = tmp_path / "frames"
    target.mkdir()
    Image.fromarray(synthetic_frames[0]).save(target / "frame_000000.tif")
    reader = VideoReader(target)
    assert reader.metadata.num_frames == 1
