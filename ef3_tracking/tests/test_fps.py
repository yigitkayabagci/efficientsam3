"""Tests for FPS averaging, warm-up exclusion and chart rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

from ef3_tracking.fps import (
    compute_fps_stats,
    fps_series_from_times,
    save_fps_chart,
)


def test_fps_series_from_times():
    assert fps_series_from_times([0.5, 0.25]) == [2.0, 4.0]
    # zero / negative durations are reported as 0 FPS rather than dividing.
    assert fps_series_from_times([0.0]) == [0.0]


def test_high_fps_warmup_frames_excluded():
    # First two frames are ~10x faster (cached seed frames), then steady ~10 FPS.
    times = [0.01, 0.01] + [0.1] * 8
    stats = compute_fps_stats(times, warmup=4, outlier_ratio=1.5)

    assert stats.excluded_indices == [0, 1]
    # Steady-state average should be ~10 FPS, not pulled up by the 100-FPS spikes.
    assert stats.average_fps == pytest.approx(10.0, abs=0.01)
    # Raw average (including warm-up) is noticeably higher.
    assert stats.raw_average_fps > stats.average_fps


def test_normal_warmup_frames_are_kept():
    # No outliers: every frame ~10 FPS -> nothing excluded even within window.
    times = [0.1] * 10
    stats = compute_fps_stats(times, warmup=4, outlier_ratio=1.5)

    assert stats.excluded_indices == []
    assert stats.average_fps == pytest.approx(10.0, abs=0.01)


def test_warmup_zero_disables_exclusion():
    times = [0.01, 0.01] + [0.1] * 8
    stats = compute_fps_stats(times, warmup=0)
    assert stats.excluded_indices == []
    assert stats.average_fps == pytest.approx(stats.raw_average_fps)


def test_only_leading_frames_are_eligible():
    # A late spike (index 6) is NOT in the warm-up window, so it stays counted.
    times = [0.1] * 6 + [0.01] + [0.1] * 3
    stats = compute_fps_stats(times, warmup=4, outlier_ratio=1.5)
    assert stats.excluded_indices == []


def test_empty_times():
    stats = compute_fps_stats([])
    assert stats.num_frames == 0
    assert stats.average_fps == 0.0


def test_save_fps_chart(tmp_path: Path):
    times = [0.01, 0.01] + [0.1] * 8
    stats = compute_fps_stats(times, warmup=4)
    out = tmp_path / "charts" / "fps.png"
    path = save_fps_chart(stats, out)
    assert path == out
    assert out.exists()
    assert out.stat().st_size > 0
