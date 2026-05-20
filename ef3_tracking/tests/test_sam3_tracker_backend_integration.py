"""Integration tests for ``Sam3TrackerBackend`` against a fake predictor.

These tests stand up a deliberate-shape mock of ``Sam3TrackerPredictor`` --
same method names, same signatures, same return shapes -- and exercise the
backend's coordinate math, propagate orchestration, multi-object handling,
and session lifecycle. If the backend ever drifts from the upstream API the
tests catch it without needing the heavy ML stack installed.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pytest
import torch

from ef3_tracking.backends.tracker_backend import Sam3TrackerBackend
from ef3_tracking.manual_tracker import (
    ManualTracker,
    make_box_selection,
    make_point_selection,
)
from ef3_tracking.prompts import BoxPrompt, ManualSelection, PointPrompt


# ---------------------------------------------------------------------------
# A fake that mirrors ``Sam3TrackerPredictor``'s API exactly.
# ---------------------------------------------------------------------------
class FakeTrackerPredictor:
    """Stand-in for ``Sam3TrackerPredictor`` with the exact same surface.

    Tracks observed call args verbatim so tests can assert on them, and
    generates deterministic masks so propagate() yields meaningful output.
    """

    def __init__(self, video_height: int = 64, video_width: int = 80, num_frames: int = 8):
        self.video_height = video_height
        self.video_width = video_width
        self.num_frames = num_frames
        self.image_size = 1008  # matches the real predictor
        self.add_calls: List[Dict[str, Any]] = []
        self.propagate_calls: List[Dict[str, Any]] = []
        self.cleared_states: List[dict] = []

    # ----- API surface used by the backend ----------------------------------
    def init_state(self, video_path: str) -> dict:
        # Mirrors the real keys the backend reads.
        return {
            "video_height": self.video_height,
            "video_width": self.video_width,
            "num_frames": self.num_frames,
            "video_path": video_path,
            "device": torch.device("cpu"),
            "_objects": {},
        }

    def add_new_points_or_box(
        self,
        inference_state: dict,
        frame_idx: int,
        obj_id: int,
        points: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        clear_old_points: bool = True,
        rel_coordinates: bool = True,
        use_prev_mem_frame: bool = False,
        normalize_coords: bool = True,
        box: Optional[torch.Tensor] = None,
    ) -> Tuple[int, List[int], torch.Tensor, torch.Tensor]:
        # Capture exactly what was passed in (post-normalisation by backend).
        self.add_calls.append(
            {
                "frame_idx": frame_idx,
                "obj_id": obj_id,
                "points": points.clone() if points is not None else None,
                "labels": labels.clone() if labels is not None else None,
                "box": box.clone() if box is not None else None,
                "rel_coordinates": rel_coordinates,
                "clear_old_points": clear_old_points,
            }
        )
        # Record the object's centroid + radius so propagate() can drift it.
        cx, cy, r = self._infer_centroid(points, box)
        inference_state["_objects"][obj_id] = {"cx": cx, "cy": cy, "r": r}

        # Real predictor returns masks for ALL currently tracked objects,
        # consolidated -- mirror that shape.
        h, w = self.video_height, self.video_width
        obj_ids = list(inference_state["_objects"].keys())
        video_res = torch.zeros(len(obj_ids), 1, h, w)
        for i, oid in enumerate(obj_ids):
            obj = inference_state["_objects"][oid]
            mask = _circle_mask(h, w, obj["cx"], obj["cy"], obj["r"])
            video_res[i, 0] = torch.from_numpy(mask.astype(np.float32) - 0.5)
        low_res = torch.zeros(len(obj_ids), 1, h // 2, w // 2)
        return frame_idx, obj_ids, low_res, video_res

    def propagate_in_video(
        self,
        inference_state: dict,
        start_frame_idx: int,
        max_frame_num_to_track: int,
        reverse: bool,
        propagate_preflight: bool = False,
    ) -> Iterator[Tuple[int, List[int], torch.Tensor, torch.Tensor, torch.Tensor]]:
        self.propagate_calls.append(
            {
                "start_frame_idx": start_frame_idx,
                "max_frame_num_to_track": max_frame_num_to_track,
                "reverse": reverse,
                "propagate_preflight": propagate_preflight,
            }
        )
        # Mirror the real processing-order behaviour (inclusive of start).
        if reverse:
            end = max(start_frame_idx - max_frame_num_to_track, 0)
            order = range(start_frame_idx, end - 1, -1)
            if start_frame_idx <= 0:
                order = [0]
        else:
            end = min(start_frame_idx + max_frame_num_to_track, self.num_frames - 1)
            order = range(start_frame_idx, end + 1)

        h, w = self.video_height, self.video_width
        obj_ids = list(inference_state["_objects"].keys())
        for f in order:
            n = len(obj_ids)
            video_res = torch.zeros(n, 1, h, w)
            low_res = torch.zeros(n, 1, h // 2, w // 2)
            obj_scores = torch.ones(n)
            for i, oid in enumerate(obj_ids):
                obj = inference_state["_objects"][oid]
                # Drift right by `f - start_frame_idx` pixels.
                drift = (f - start_frame_idx) if not reverse else -(start_frame_idx - f)
                cx = int(np.clip(obj["cx"] + drift, 0, w - 1))
                mask = _circle_mask(h, w, cx, obj["cy"], obj["r"])
                video_res[i, 0] = torch.from_numpy(mask.astype(np.float32) - 0.5)
            yield f, obj_ids, low_res, video_res, obj_scores

    def clear_all_points_in_video(self, inference_state: dict) -> None:
        self.cleared_states.append(inference_state)
        inference_state["_objects"] = {}

    # ----- helpers ---------------------------------------------------------
    def _infer_centroid(self, points, box) -> Tuple[int, int, int]:
        h, w = self.video_height, self.video_width
        if box is not None:
            # box is in model-pixel coords (image_size=1008) since the backend
            # passed rel_coordinates=True. Convert back to video pixel coords
            # for the mock to reason about.
            b = box.tolist()
            cx = int(((b[0] + b[2]) / 2.0) / self.image_size * w)
            cy = int(((b[1] + b[3]) / 2.0) / self.image_size * h)
            r = max(4, int(abs(b[2] - b[0]) / self.image_size * w / 2))
            return cx, cy, r
        if points is not None and points.numel() > 0:
            # points shape (1, N, 2) in model-pixel coords.
            pts = points.squeeze(0).tolist()
            cx = int(sum(p[0] for p in pts) / len(pts) / self.image_size * w)
            cy = int(sum(p[1] for p in pts) / len(pts) / self.image_size * h)
            return cx, cy, max(4, min(h, w) // 8)
        return w // 2, h // 2, 8


def _circle_mask(h: int, w: int, cx: int, cy: int, r: int) -> np.ndarray:
    ys, xs = np.ogrid[:h, :w]
    return (xs - cx) ** 2 + (ys - cy) ** 2 <= r * r


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_predictor() -> FakeTrackerPredictor:
    return FakeTrackerPredictor(video_height=64, video_width=80, num_frames=8)


def test_init_state_path_round_trip(fake_predictor: FakeTrackerPredictor):
    backend = Sam3TrackerBackend(fake_predictor)
    sid = backend.start_session("dummy.mp4")
    state = backend._sessions[sid]
    assert state["video_path"] == "dummy.mp4"
    assert state["num_frames"] == 8


def test_add_text_prompt_raises_not_implemented(fake_predictor):
    backend = Sam3TrackerBackend(fake_predictor)
    sid = backend.start_session("d.mp4")
    with pytest.raises(NotImplementedError):
        backend.add_text_prompt(sid, 0, "anything")


def test_add_box_passes_xyxy_in_normalized_coords(fake_predictor):
    backend = Sam3TrackerBackend(fake_predictor)
    sid = backend.start_session("d.mp4")
    # 80x64 frame; box covers right half of the frame.
    # Normalized xywh: x=0.5, y=0, w=0.5, h=1.0 -> xyxy=0.5,0,1.0,1.0
    backend.add_geometric_prompt(
        session_id=sid,
        frame_idx=0,
        obj_id=7,
        bounding_boxes=[[0.5, 0.0, 0.5, 1.0]],
        bounding_box_labels=[1],
    )
    call = fake_predictor.add_calls[-1]
    assert call["obj_id"] == 7
    assert call["frame_idx"] == 0
    assert call["box"] is not None
    # The backend passes normalized xyxy (the real predictor multiplies by
    # image_size when rel_coordinates=True -- our fake mirrors this).
    box = call["box"].tolist()
    assert box == pytest.approx([0.5, 0.0, 1.0, 1.0], abs=1e-6)
    assert call["rel_coordinates"] is True
    assert call["clear_old_points"] is True
    assert call["points"] is None


def test_add_points_normalizes_by_video_resolution(fake_predictor):
    backend = Sam3TrackerBackend(fake_predictor)
    sid = backend.start_session("d.mp4")
    backend.add_geometric_prompt(
        session_id=sid,
        frame_idx=0,
        obj_id=0,
        points=[[40.0, 32.0], [60.0, 16.0]],  # pixel coords in 80x64 frame
        point_labels=[1, 0],
    )
    call = fake_predictor.add_calls[-1]
    pts = call["points"].tolist()
    # Expected normalized: [40/80, 32/64] = [0.5, 0.5]; [60/80, 16/64] = [0.75, 0.25]
    assert pts[0] == pytest.approx([0.5, 0.5], abs=1e-5)
    assert pts[1] == pytest.approx([0.75, 0.25], abs=1e-5)
    labels = call["labels"].tolist()
    assert labels == [1, 0]


def test_propagate_yields_all_frames_exactly_once_with_seed_zero(fake_predictor):
    backend = Sam3TrackerBackend(fake_predictor)
    sid = backend.start_session("d.mp4")
    backend.add_geometric_prompt(
        sid, frame_idx=0, obj_id=0,
        bounding_boxes=[[0.1, 0.1, 0.2, 0.2]],
        bounding_box_labels=[1],
    )
    frame_indices = [resp["frame_index"] for resp in backend.propagate(sid)]
    assert frame_indices == list(range(8))
    # Only the forward call was made (seed at 0 means no reverse needed).
    assert len(fake_predictor.propagate_calls) == 1
    assert fake_predictor.propagate_calls[0]["reverse"] is False
    assert fake_predictor.propagate_calls[0]["propagate_preflight"] is True


def test_propagate_with_mid_video_seed_runs_forward_then_reverse(fake_predictor):
    backend = Sam3TrackerBackend(fake_predictor)
    sid = backend.start_session("d.mp4")
    backend.add_geometric_prompt(
        sid, frame_idx=3, obj_id=0,
        bounding_boxes=[[0.4, 0.4, 0.1, 0.1]],
        bounding_box_labels=[1],
    )
    frame_indices = [resp["frame_index"] for resp in backend.propagate(sid)]
    # forward: [3,4,5,6,7]; reverse: [2,1,0] -- every frame once.
    assert sorted(frame_indices) == list(range(8))
    assert len(frame_indices) == 8
    assert len(fake_predictor.propagate_calls) == 2
    fwd, rev = fake_predictor.propagate_calls
    assert fwd["reverse"] is False
    assert fwd["start_frame_idx"] == 3
    assert fwd["propagate_preflight"] is True
    assert rev["reverse"] is True
    assert rev["start_frame_idx"] == 2  # seed-1 to avoid duplicating frame 3
    assert rev["propagate_preflight"] is False


def test_propagate_emits_logit_thresholded_boolean_masks(fake_predictor):
    backend = Sam3TrackerBackend(fake_predictor)
    sid = backend.start_session("d.mp4")
    backend.add_geometric_prompt(
        sid, frame_idx=0, obj_id=0,
        bounding_boxes=[[0.25, 0.25, 0.25, 0.25]],
        bounding_box_labels=[1],
    )
    first = next(iter(backend.propagate(sid)))
    out = first["outputs"]
    assert 0 in out
    mask = out[0]["mask"]
    assert mask.dtype == np.bool_
    assert mask.shape == (64, 80)
    assert mask.any()  # logits>0 inside the circle


def test_propagate_handles_multi_object(fake_predictor):
    backend = Sam3TrackerBackend(fake_predictor)
    sid = backend.start_session("d.mp4")
    backend.add_geometric_prompt(sid, 0, 0, bounding_boxes=[[0.1, 0.1, 0.1, 0.1]], bounding_box_labels=[1])
    backend.add_geometric_prompt(sid, 0, 1, bounding_boxes=[[0.7, 0.5, 0.1, 0.1]], bounding_box_labels=[1])
    first = next(iter(backend.propagate(sid)))
    assert set(first["outputs"].keys()) == {0, 1}
    assert first["outputs"][0]["mask"].any()
    assert first["outputs"][1]["mask"].any()


def test_close_session_calls_clear_all_points(fake_predictor):
    backend = Sam3TrackerBackend(fake_predictor)
    sid = backend.start_session("d.mp4")
    backend.add_geometric_prompt(sid, 0, 0, bounding_boxes=[[0.1, 0.1, 0.1, 0.1]], bounding_box_labels=[1])
    backend.close_session(sid)
    assert len(fake_predictor.cleared_states) == 1
    assert sid not in backend._sessions
    assert sid not in backend._seed_frames


def test_close_session_on_missing_id_is_safe(fake_predictor):
    backend = Sam3TrackerBackend(fake_predictor)
    backend.close_session("does-not-exist")  # should not raise


def test_unknown_session_raises(fake_predictor):
    backend = Sam3TrackerBackend(fake_predictor)
    with pytest.raises(RuntimeError):
        backend.add_geometric_prompt("nope", 0, 0, bounding_boxes=[[0, 0, 0.5, 0.5]], bounding_box_labels=[1])


def test_manual_tracker_full_pipeline_against_fake_predictor(fake_predictor):
    """End-to-end: ManualTracker -> Sam3TrackerBackend -> FakeTrackerPredictor."""
    tracker = ManualTracker(Sam3TrackerBackend(fake_predictor), label="car")
    with tracker as t:
        t.open("src.mp4")
        t.set_frame_size(80, 64)
        seed = t.add_selection(make_box_selection(40, 32, 60, 48, obj_id=0))
        assert len(seed) == 1
        assert seed[0].obj_id == 0
        assert seed[0].label == "car"
        assert seed[0].mask is not None

        result = t.collect(width=80, height=64)
        assert result.num_frames() == 8
        assert result.num_objects() == 1

        # Mask drifts right as expected by the fake's propagation logic.
        track = result.object_track(0)
        xs = []
        for _, obj in track:
            ys, x_idx = obj.mask.nonzero()
            xs.append(x_idx.mean())
        assert xs == sorted(xs)


def test_box_and_points_combined(fake_predictor):
    """Mixing a box prompt and a refinement click on the same selection works."""
    backend = Sam3TrackerBackend(fake_predictor)
    sid = backend.start_session("d.mp4")
    backend.add_geometric_prompt(
        sid, frame_idx=0, obj_id=0,
        points=[[40, 32]],
        point_labels=[1],
        bounding_boxes=[[0.25, 0.25, 0.5, 0.5]],
        bounding_box_labels=[1],
    )
    call = fake_predictor.add_calls[-1]
    assert call["box"] is not None
    assert call["points"] is not None
    # Box should be xyxy in normalized space.
    assert call["box"].tolist() == pytest.approx([0.25, 0.25, 0.75, 0.75], abs=1e-6)
