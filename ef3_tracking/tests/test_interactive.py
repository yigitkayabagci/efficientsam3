"""Tests for ``InteractiveSelector`` -- the logic surface, no GUI."""

from __future__ import annotations

import numpy as np
import pytest

from ef3_tracking.interactive import InteractiveSelector
from ef3_tracking.prompts import BoxPrompt, PointPrompt


def _drag(sel: InteractiveSelector, x1: int, y1: int, x2: int, y2: int) -> None:
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, x1, y1)
    sel.feed_event(InteractiveSelector.EVENT_MOUSEMOVE, (x1 + x2) // 2, (y1 + y2) // 2)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONUP, x2, y2)


def test_left_click_becomes_positive_point():
    sel = InteractiveSelector()
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, 100, 100)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONUP, 100, 100)
    assert sel.current_box is None
    pts = sel.current_points
    assert len(pts) == 1
    assert pts[0].label == 1
    assert (pts[0].x, pts[0].y) == (100, 100)


def test_left_drag_becomes_box():
    sel = InteractiveSelector()
    _drag(sel, 50, 60, 200, 220)
    box = sel.current_box
    assert isinstance(box, BoxPrompt)
    assert (box.x1, box.y1, box.x2, box.y2) == (50, 60, 200, 220)
    assert sel.current_points == ()


def test_drag_inverted_direction_normalises():
    sel = InteractiveSelector()
    # User drags from bottom-right to top-left.
    _drag(sel, 200, 220, 50, 60)
    box = sel.current_box
    assert (box.x1, box.y1, box.x2, box.y2) == (50, 60, 200, 220)


def test_tiny_drag_collapses_into_a_click():
    sel = InteractiveSelector()
    _drag(sel, 100, 100, 102, 101)
    assert sel.current_box is None
    assert len(sel.current_points) == 1
    assert sel.current_points[0].label == 1


def test_right_click_is_negative_point():
    sel = InteractiveSelector()
    sel.feed_event(InteractiveSelector.EVENT_RBUTTONDOWN, 80, 90)
    assert len(sel.current_points) == 1
    assert sel.current_points[0].label == 0


def test_multiple_clicks_accumulate():
    sel = InteractiveSelector()
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, 10, 10)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONUP, 10, 10)
    sel.feed_event(InteractiveSelector.EVENT_RBUTTONDOWN, 50, 50)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, 30, 30)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONUP, 30, 30)
    labels = [p.label for p in sel.current_points]
    assert labels == [1, 0, 1]


def test_undo_last_point_pops():
    sel = InteractiveSelector()
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, 10, 10)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONUP, 10, 10)
    sel.feed_event(InteractiveSelector.EVENT_RBUTTONDOWN, 20, 20)
    sel.undo_last_point()
    assert len(sel.current_points) == 1
    assert sel.current_points[0].label == 1


def test_reset_clears_everything_for_current_object():
    sel = InteractiveSelector()
    _drag(sel, 0, 0, 50, 50)
    sel.feed_event(InteractiveSelector.EVENT_RBUTTONDOWN, 100, 100)
    sel.reset_current()
    assert sel.current_box is None
    assert sel.current_points == ()


def test_clear_box_only():
    sel = InteractiveSelector()
    _drag(sel, 0, 0, 50, 50)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, 200, 200)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONUP, 200, 200)
    sel.clear_box()
    assert sel.current_box is None
    assert len(sel.current_points) == 1


def test_next_object_commits_and_bumps_id():
    sel = InteractiveSelector(initial_obj_id=0)
    _drag(sel, 0, 0, 30, 30)
    sel.next_object()
    sels = sel.selections()
    assert len(sels) == 1
    assert sels[0].obj_id == 0
    assert sel.current_obj_id == 1
    # second object
    _drag(sel, 100, 100, 150, 150)
    final = sel.selections()
    assert [s.obj_id for s in final] == [0, 1]


def test_has_current_selection_only_when_valid():
    sel = InteractiveSelector()
    assert not sel.has_current_selection()
    # only a negative point -> NOT a valid selection
    sel.feed_event(InteractiveSelector.EVENT_RBUTTONDOWN, 10, 10)
    assert not sel.has_current_selection()
    # add a positive point -> valid
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, 20, 20)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONUP, 20, 20)
    assert sel.has_current_selection()


def test_commit_without_valid_selection_returns_none():
    sel = InteractiveSelector()
    assert sel.commit_current_object() is None
    sel.feed_event(InteractiveSelector.EVENT_RBUTTONDOWN, 5, 5)  # negative only
    assert sel.commit_current_object() is None


def test_mouse_move_updates_cursor_for_preview():
    sel = InteractiveSelector()
    sel.feed_event(InteractiveSelector.EVENT_MOUSEMOVE, 42, 73)
    assert sel.cursor == (42, 73)


def test_drag_in_progress_records_start():
    sel = InteractiveSelector()
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, 10, 20)
    sel.feed_event(InteractiveSelector.EVENT_MOUSEMOVE, 50, 60)
    assert sel.drag_start == (10, 20)
    assert sel.cursor == (50, 60)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONUP, 80, 90)
    assert sel.drag_start is None


def test_render_returns_modified_frame():
    sel = InteractiveSelector()
    _drag(sel, 20, 20, 80, 80)
    frame = np.full((100, 100, 3), 30, dtype=np.uint8)
    out = sel.render(frame)
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)


def test_render_handles_empty_state():
    sel = InteractiveSelector()
    frame = np.full((100, 100, 3), 30, dtype=np.uint8)
    out = sel.render(frame)
    np.testing.assert_array_equal(out, frame)  # nothing drawn


def test_selections_includes_only_committed_until_current_is_valid():
    sel = InteractiveSelector(initial_obj_id=2)
    assert sel.selections() == []
    _drag(sel, 0, 0, 10, 10)
    sels = sel.selections()
    # current is valid, gets included
    assert len(sels) == 1
    assert sels[0].obj_id == 2


def test_select_raises_helpful_error_when_imshow_missing(monkeypatch):
    """If cv2.imshow is unavailable (headless build), surface a clear message."""
    sel = InteractiveSelector()

    # Pretend cv2 is the installed headless build.
    import cv2

    monkeypatch.delattr(cv2, "imshow", raising=False)
    with pytest.raises(RuntimeError, match="imshow"):
        sel.select(np.zeros((10, 10, 3), dtype=np.uint8))


def test_select_raises_helpful_error_when_no_display():
    """The installed cv2 has imshow but no display -- namedWindow throws."""
    sel = InteractiveSelector()
    # This is the actual state of the test environment (headless build).
    with pytest.raises(RuntimeError, match="(?i)display|gui|headless"):
        sel.select(np.zeros((10, 10, 3), dtype=np.uint8))


def test_selections_feed_into_real_pipeline_via_manual_tracker():
    """End-to-end: scripted events -> selections -> ManualTracker -> mock backend.

    This is the integration equivalent of the interactive CLI flow, minus the
    cv2 window. Catches drift between InteractiveSelector and ManualTracker.
    """
    from ef3_tracking.backends.mock import MockTrackerBackend
    from ef3_tracking.manual_tracker import ManualTracker

    sel = InteractiveSelector()
    # Drag a box across a notional 80x64 frame.
    _drag(sel, 10, 10, 60, 50)
    # Add a refinement click.
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONDOWN, 30, 25)
    sel.feed_event(InteractiveSelector.EVENT_LBUTTONUP, 30, 25)
    selections = sel.selections()
    assert len(selections) == 1
    assert selections[0].box is not None
    assert len(selections[0].points) == 1

    backend = MockTrackerBackend(num_frames=6, width=80, height=64)
    tracker = ManualTracker(backend, label="obj")
    with tracker as t:
        t.open("source")
        t.set_frame_size(80, 64)
        seed = t.add_selection(selections[0])
        assert len(seed) == 1
        result = t.collect(width=80, height=64)
        assert result.num_frames() == 6
        assert result.num_objects() == 1
