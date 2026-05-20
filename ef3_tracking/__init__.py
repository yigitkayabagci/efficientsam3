"""EfficientSAM3 edge tracking package.

Tracks objects across a video on edge devices such as NVIDIA Jetson Orin AGX,
exposing two cleanly separated *pipelines*:

    * **Manual pipeline** (``ManualTracker`` + ``Sam3TrackerBackend``) --
      SAM2-style click/box-only tracking. NO text encoder, NO detector
      transformer; the lightest possible config on the edge.
    * **Text pipeline** (``TextTracker`` + ``Sam3VGBackend``) -- user passes a
      natural-language prompt; the ViT-based MobileCLIP text encoder grounds
      it on the seed frame and propagates each grounded instance through the
      video.

The package is intentionally split into small modules with no cross-imports of
the heavy ML stack at top level, so unit tests can run with mocked backends.
"""

from .config import EdgeConfig
from .prompts import BoxPrompt, PointPrompt, TextPrompt
from .tracker import TrackedObject, TrackingResult
from .manual_tracker import ManualTracker
from .text_tracker import TextTracker
from .pipeline import TrackingPipeline
from .video_io import VideoReader, VideoWriter

__all__ = [
    "EdgeConfig",
    "BoxPrompt",
    "PointPrompt",
    "TextPrompt",
    "TrackedObject",
    "TrackingResult",
    "ManualTracker",
    "TextTracker",
    "TrackingPipeline",
    "VideoReader",
    "VideoWriter",
]

__version__ = "0.1.0"
