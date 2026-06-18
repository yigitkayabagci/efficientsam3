"""Per-frame FPS measurement, averaging and charting.

The pipeline records how long each propagated frame took (see
``TrackingResult.frame_times``). This module turns those raw durations into:

* an instantaneous FPS value per frame,
* a robust *average* FPS that can drop the first few "warm-up" frames, and
* an optional matplotlib chart (PNG) for a quick visual sanity check.

Why drop warm-up frames? With SAM3 the seed frame (and the couple of frames
right after it) are often already computed during seeding, so the first
``propagate()`` yields come back almost instantly and report an artificially
*high* FPS. Including them inflates the reported average, so by default the
first few frames are eligible for exclusion -- but only when they really are
outliers relative to the steady-state median (see ``average_fps``).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


@dataclass
class FpsStats:
    """Summary of a tracking run's throughput."""

    fps_series: List[float]          # instantaneous FPS, in propagation order
    average_fps: float               # steady-state average (warm-up excluded)
    excluded_indices: List[int]      # frame positions dropped from the average
    raw_average_fps: float           # average over *all* frames, for comparison

    @property
    def num_frames(self) -> int:
        return len(self.fps_series)


def fps_series_from_times(frame_times: Sequence[float]) -> List[float]:
    """Convert per-frame durations (seconds) into instantaneous FPS values."""
    return [1.0 / t if t > 0 else 0.0 for t in frame_times]


def compute_fps_stats(
    frame_times: Sequence[float],
    *,
    warmup: int = 4,
    outlier_ratio: float = 1.5,
) -> FpsStats:
    """Compute average FPS, optionally dropping high-FPS warm-up frames.

    Parameters
    ----------
    frame_times:
        Per-frame processing durations in seconds, in propagation order.
    warmup:
        How many *leading* frames are *eligible* to be excluded from the
        average. Set to ``0`` to disable warm-up handling entirely.
    outlier_ratio:
        A leading frame is excluded only if its FPS exceeds
        ``outlier_ratio * median(steady_state_fps)``. This matches the intent
        of "if the first 3-4 frames are very high FPS, leave them out": a
        warm-up frame that runs at a normal rate is kept.
    """
    fps = fps_series_from_times(frame_times)
    n = len(fps)
    if n == 0:
        return FpsStats([], 0.0, [], 0.0)

    raw_avg = sum(fps) / n
    warmup = max(0, min(warmup, n))

    # Steady-state reference = everything after the warm-up window (fallback to
    # all frames when the clip is shorter than the window).
    tail = fps[warmup:] if warmup < n else []
    reference = tail if tail else fps
    median_ref = statistics.median(reference)

    excluded: List[int] = []
    kept: List[float] = []
    for i, f in enumerate(fps):
        if i < warmup and median_ref > 0 and f > outlier_ratio * median_ref:
            excluded.append(i)
        else:
            kept.append(f)

    if not kept:  # everything got excluded (degenerate) -> fall back to raw
        kept = list(fps)
        excluded = []

    return FpsStats(
        fps_series=fps,
        average_fps=sum(kept) / len(kept),
        excluded_indices=excluded,
        raw_average_fps=raw_avg,
    )


def save_fps_chart(
    stats: FpsStats,
    output_path: str | Path,
    *,
    frame_indices: Optional[Sequence[int]] = None,
    title: str = "EfficientSAM3 tracking throughput",
) -> Path:
    """Render a per-frame FPS chart to ``output_path`` (PNG).

    Excluded warm-up frames are marked in red; the steady-state average is
    drawn as a dashed horizontal line. Requires ``matplotlib``.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless / edge-friendly backend
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised via error message
        raise RuntimeError(
            "matplotlib is required for --fps-chart; install it with "
            "`pip install matplotlib`."
        ) from exc

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fps = stats.fps_series
    xs = list(frame_indices) if frame_indices is not None else list(range(len(fps)))
    excluded = set(stats.excluded_indices)

    kept_x = [x for i, x in enumerate(xs) if i not in excluded]
    kept_y = [f for i, f in enumerate(fps) if i not in excluded]
    drop_x = [x for i, x in enumerate(xs) if i in excluded]
    drop_y = [f for i, f in enumerate(fps) if i in excluded]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(xs, fps, color="#bbbbbb", linewidth=1.0, zorder=1)
    ax.scatter(kept_x, kept_y, s=18, color="#1f77b4", label="counted frames", zorder=2)
    if drop_x:
        ax.scatter(
            drop_x,
            drop_y,
            s=36,
            color="#d62728",
            marker="x",
            label="excluded warm-up frames",
            zorder=3,
        )
    ax.axhline(
        stats.average_fps,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.5,
        label=f"avg = {stats.average_fps:.1f} FPS",
    )

    ax.set_xlabel("frame")
    ax.set_ylabel("FPS")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
