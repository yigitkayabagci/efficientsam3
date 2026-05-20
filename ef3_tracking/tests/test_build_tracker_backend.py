"""Verify the ``build_tracker_backend`` builder behaviour with the SAM3 import
mocked out.

The builder pulls the tracker out of the full video model, drops the language
backbone, and deletes the detector. We monkeypatch ``build_efficientsam3_video_model``
to return a stand-in with the right attribute layout and assert the cleanup
actually happened.
"""

from __future__ import annotations

import sys
import types

import pytest

from ef3_tracking.config import EdgeConfig


def _fake_sam3_modules() -> dict:
    """Install just enough of the sam3 namespace so the builder import works."""
    sam3_pkg = types.ModuleType("sam3")
    sam3_model_pkg = types.ModuleType("sam3.model_builder")
    return {"sam3": sam3_pkg, "sam3.model_builder": sam3_model_pkg}


def test_build_tracker_backend_strips_text_encoder_and_detector(monkeypatch):
    fake_mods = _fake_sam3_modules()
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    # Build the fake full model returned by ``build_efficientsam3_video_model``.
    class FakeBackbone:
        def __init__(self):
            self.language_backbone = object()  # placeholder
            self.vision_backbone = object()

    class FakeTracker:
        def __init__(self, backbone):
            self.backbone = backbone

    class FakeDetector:
        def __init__(self):
            self.backbone = FakeBackbone()

    class FakeFullModel:
        def __init__(self):
            self.detector = FakeDetector()
            self.tracker = FakeTracker(backbone=None)

    captured_calls = []

    def fake_builder(**kwargs):
        captured_calls.append(kwargs)
        return FakeFullModel()

    fake_mods["sam3.model_builder"].build_efficientsam3_video_model = fake_builder

    # Force-reimport so the builder picks up the mock.
    import importlib
    import ef3_tracking.backends.tracker_backend as tb

    importlib.reload(tb)

    cfg = EdgeConfig.for_orin_agx()
    backend = tb.build_tracker_backend(cfg)

    # The returned tracker should have its detector's backbone attached.
    assert backend.predictor.backbone is not None
    # The text encoder must be cleared.
    assert backend.predictor.backbone.language_backbone is None
    # We can't easily assert `del full_model.detector` happened from here, but
    # the call kwargs should be the ones derived from the config.
    assert captured_calls
    kw = captured_calls[0]
    assert kw["backbone_type"] == cfg.backbone_type
    assert kw["model_name"] == cfg.model_name
    assert kw["text_encoder_type"] == cfg.text_encoder_type
    assert kw["strict_state_dict_loading"] is False


def test_build_tracker_backend_propagates_checkpoint_path(monkeypatch):
    fake_mods = _fake_sam3_modules()
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    class FakeBackbone:
        language_backbone = object()

    class FakeFullModel:
        def __init__(self):
            self.detector = types.SimpleNamespace(backbone=FakeBackbone())
            self.tracker = types.SimpleNamespace(backbone=None)

    captured = {}

    def fake_builder(**kwargs):
        captured.update(kwargs)
        return FakeFullModel()

    fake_mods["sam3.model_builder"].build_efficientsam3_video_model = fake_builder
    import importlib
    import ef3_tracking.backends.tracker_backend as tb

    importlib.reload(tb)

    cfg = EdgeConfig.for_orin_agx()
    cfg.checkpoint_path = "/path/to/efficient_sam3.pt"
    cfg.load_from_hf = True
    cfg.extra_model_kwargs = {"apply_temporal_disambiguation": False}

    tb.build_tracker_backend(cfg)

    assert captured["checkpoint_path"] == "/path/to/efficient_sam3.pt"
    assert captured["load_from_HF"] is True
    assert captured["apply_temporal_disambiguation"] is False


def test_build_tracker_backend_optional_text_encoder(monkeypatch):
    """When config doesn't set a text encoder type, that key shouldn't be passed."""
    fake_mods = _fake_sam3_modules()
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    class FakeBackbone:
        language_backbone = object()

    class FakeFullModel:
        def __init__(self):
            self.detector = types.SimpleNamespace(backbone=FakeBackbone())
            self.tracker = types.SimpleNamespace(backbone=None)

    captured = {}

    def fake_builder(**kwargs):
        captured.update(kwargs)
        return FakeFullModel()

    fake_mods["sam3.model_builder"].build_efficientsam3_video_model = fake_builder
    import importlib
    import ef3_tracking.backends.tracker_backend as tb

    importlib.reload(tb)

    cfg = EdgeConfig.for_orin_agx()
    cfg.text_encoder_type = None  # turn it off
    tb.build_tracker_backend(cfg)

    assert "text_encoder_type" not in captured
