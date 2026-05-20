"""Backend adapters for the trackers.

Two real backends + one mock are exported:

    * ``Sam3VGBackend``        -- text-capable (visual grounding). Loads the
      MobileCLIP-S0 student text encoder + the full SAM3 detector path. Use
      this with ``TextTracker``.
    * ``Sam3TrackerBackend``   -- SAM2-style, click/box only. Drops the text
      encoder and the detector transformer after the checkpoint load. Use
      this with ``ManualTracker`` for the lightest path on the edge.
    * ``MockBackend``          -- synthesises masks for tests and CLI dry-runs.

All three implement the same ``BackendProtocol`` so the trackers and pipeline
are unaware of the wiring.
"""

from .mock import MockBackend, MockTrackerBackend
from .sam3_backend import (
    Sam3EdgeBackend,        # deprecated alias for Sam3VGBackend
    Sam3VGBackend,
    build_edge_backend,     # deprecated alias for build_vg_backend
    build_vg_backend,
)
from .tracker_backend import Sam3TrackerBackend, build_tracker_backend

__all__ = [
    "MockBackend",
    "MockTrackerBackend",
    "Sam3VGBackend",
    "Sam3TrackerBackend",
    "build_vg_backend",
    "build_tracker_backend",
    # deprecated aliases:
    "Sam3EdgeBackend",
    "build_edge_backend",
]
