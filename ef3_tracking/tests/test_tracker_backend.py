"""Tests for the split between VG (text) and tracker-only (manual) backends."""

from __future__ import annotations

import pytest

from ef3_tracking.backends import (
    MockBackend,
    MockTrackerBackend,
    Sam3TrackerBackend,
    Sam3VGBackend,
)
from ef3_tracking.manual_tracker import ManualTracker, make_box_selection
from ef3_tracking.text_tracker import TextTracker


def test_mock_tracker_backend_rejects_text():
    backend = MockTrackerBackend(num_frames=4, width=80, height=64)
    sid = backend.start_session("src")
    with pytest.raises(NotImplementedError):
        backend.add_text_prompt(sid, frame_idx=0, text="anything")


def test_mock_tracker_backend_accepts_geometric_prompts():
    backend = MockTrackerBackend(num_frames=4, width=80, height=64)
    sid = backend.start_session("src")
    resp = backend.add_geometric_prompt(
        sid,
        frame_idx=0,
        obj_id=0,
        bounding_boxes=[[0.1, 0.1, 0.3, 0.3]],
        bounding_box_labels=[1],
    )
    assert 0 in resp["outputs"]
    assert resp["outputs"][0]["mask"].any()


def test_manual_tracker_works_with_tracker_only_backend():
    backend = MockTrackerBackend(num_frames=5, width=80, height=64)
    tracker = ManualTracker(backend)
    with tracker as t:
        t.open("src")
        t.set_frame_size(80, 64)
        objs = t.add_selection(make_box_selection(10, 10, 50, 50))
        assert len(objs) == 1
        result = t.collect(width=80, height=64)
        assert result.num_frames() == 5
        assert result.num_objects() == 1


def test_text_tracker_explodes_on_tracker_only_backend():
    """Wiring a TextTracker to a tracker-only backend must blow up early."""
    backend = MockTrackerBackend(num_frames=4)
    tracker = TextTracker(backend)
    tracker.open("src")
    with pytest.raises(NotImplementedError):
        tracker.set_prompt("anything")
    tracker.close()


def test_classes_are_distinct_inheritance():
    """Sanity: VG and Tracker backends are NOT the same class."""
    assert Sam3VGBackend is not Sam3TrackerBackend
    assert issubclass(MockTrackerBackend, MockBackend)


def test_protocol_compliance_for_both_mocks():
    """Both mocks must implement every BackendProtocol method."""
    from ef3_tracking.tracker import BackendProtocol

    for cls in (MockBackend, MockTrackerBackend):
        for method in (
            "start_session",
            "add_text_prompt",
            "add_geometric_prompt",
            "propagate",
            "close_session",
        ):
            assert hasattr(cls, method), f"{cls.__name__} missing {method}"

    # MockBackend must satisfy BackendProtocol (abstract base).
    assert issubclass(MockBackend, BackendProtocol)
    assert issubclass(MockTrackerBackend, BackendProtocol)
