"""Integration tests for ``Sam3VGBackend`` against a fake VG predictor.

The fake mimics ``Sam3VideoPredictorMultiGPU``'s actual response shape -- the
field-keyed ``outputs`` dict produced by ``Sam3VideoInference._postprocess_output``
-- so the test verifies that ``Sam3VGBackend`` correctly transposes it into
the obj-keyed shape the trackers expect.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List

import numpy as np
import pytest
import torch

from ef3_tracking.backends.sam3_backend import Sam3VGBackend, _normalize_response
from ef3_tracking.text_tracker import TextTracker


class FakeVGPredictor:
    """Stand-in for ``Sam3VideoPredictorMultiGPU``.

    ``add_prompt`` and ``propagate_in_video`` return the same field-keyed
    ``outputs`` shape the real predictor does, including torch tensors and
    numpy arrays exactly where the real one does.
    """

    def __init__(self, num_frames: int = 6, width: int = 80, height: int = 64):
        self.num_frames = num_frames
        self.W = width
        self.H = height
        self.requests: List[Dict[str, Any]] = []
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self.requests.append(request)
        rtype = request["type"]
        if rtype == "start_session":
            sid = "fake-session"
            self._sessions[sid] = {"prompt": None, "objects": {}}
            return {"session_id": sid}
        if rtype == "close_session":
            self._sessions.pop(request["session_id"], None)
            return {"is_success": True}
        if rtype == "add_prompt":
            return self._add_prompt(request)
        raise RuntimeError(f"unknown request: {rtype}")

    def handle_stream_request(self, request: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        self.requests.append(request)
        if request["type"] != "propagate_in_video":
            raise RuntimeError("unsupported stream request")
        sid = request["session_id"]
        sess = self._sessions[sid]
        objects = sess["objects"]
        for f in range(self.num_frames):
            yield self._build_frame(f, objects)

    def _add_prompt(self, request: Dict[str, Any]) -> Dict[str, Any]:
        sid = request["session_id"]
        sess = self._sessions[sid]
        frame_idx = request["frame_index"]
        # Text prompt: synthesize a single object in the middle of frame 0.
        if request.get("text"):
            sess["prompt"] = request["text"]
            sess["objects"] = {0: {"cx": self.W // 2, "cy": self.H // 2, "r": 6}}
        elif request.get("bounding_boxes"):
            obj_id = request.get("obj_id", 0)
            bx, by, bw, bh = request["bounding_boxes"][0]
            sess["objects"][obj_id] = {
                "cx": int((bx + bw / 2) * self.W),
                "cy": int((by + bh / 2) * self.H),
                "r": max(4, int(bw * self.W / 2)),
            }
        return self._build_frame(frame_idx, sess["objects"])

    def _build_frame(self, frame_idx: int, objects: Dict[int, Dict[str, int]]) -> Dict[str, Any]:
        # Real predictor returns field-keyed numpy + tensors.
        if not objects:
            outputs = {
                "out_obj_ids": np.zeros(0, dtype=np.int64),
                "out_binary_masks": np.zeros((0, self.H, self.W), dtype=bool),
                "out_probs": np.zeros(0, dtype=np.float32),
                "out_boxes_xywh": np.zeros((0, 4), dtype=np.float32),
                "frame_stats": None,
            }
        else:
            obj_ids = sorted(objects.keys())
            masks = np.zeros((len(obj_ids), self.H, self.W), dtype=bool)
            probs = np.zeros(len(obj_ids), dtype=np.float32)
            boxes = np.zeros((len(obj_ids), 4), dtype=np.float32)
            ys, xs = np.ogrid[: self.H, : self.W]
            for i, oid in enumerate(obj_ids):
                obj = objects[oid]
                # Drift right by `frame_idx` to simulate motion.
                cx = min(self.W - 1, obj["cx"] + frame_idx)
                mask = (xs - cx) ** 2 + (ys - obj["cy"]) ** 2 <= obj["r"] ** 2
                masks[i] = mask
                probs[i] = 0.9
                # normalized xywh box
                x_min = max(0, cx - obj["r"]) / self.W
                y_min = max(0, obj["cy"] - obj["r"]) / self.H
                box_w = min(self.W, 2 * obj["r"]) / self.W
                box_h = min(self.H, 2 * obj["r"]) / self.H
                boxes[i] = [x_min, y_min, box_w, box_h]
            outputs = {
                # Real predictor sometimes returns torch tensors, sometimes np.
                # Mix both formats here to exercise _to_numpy.
                "out_obj_ids": torch.tensor(obj_ids, dtype=torch.int64),
                "out_binary_masks": masks,
                "out_probs": torch.tensor(probs),
                "out_boxes_xywh": boxes,
                "frame_stats": None,
            }
        return {"frame_index": frame_idx, "outputs": outputs}


@pytest.fixture
def fake_vg() -> FakeVGPredictor:
    return FakeVGPredictor(num_frames=6, width=80, height=64)


# ---- _normalize_response unit tests -----------------------------------------

def test_normalize_response_empty_outputs():
    out = _normalize_response({"frame_index": 0, "outputs": None})
    assert out == {"frame_index": 0, "outputs": {}}


def test_normalize_response_no_objects():
    raw = {
        "frame_index": 2,
        "outputs": {
            "out_obj_ids": np.zeros(0, dtype=np.int64),
            "out_binary_masks": np.zeros((0, 5, 5), dtype=bool),
            "out_probs": np.zeros(0, dtype=np.float32),
            "out_boxes_xywh": np.zeros((0, 4), dtype=np.float32),
        },
    }
    assert _normalize_response(raw) == {"frame_index": 2, "outputs": {}}


def test_normalize_response_full_field_keyed():
    raw = {
        "frame_index": 3,
        "outputs": {
            "out_obj_ids": np.array([5, 9], dtype=np.int64),
            "out_binary_masks": np.zeros((2, 64, 80), dtype=bool),
            "out_probs": np.array([0.8, 0.6], dtype=np.float32),
            "out_boxes_xywh": np.array(
                [[0.25, 0.25, 0.25, 0.25], [0.0, 0.5, 0.5, 0.5]],
                dtype=np.float32,
            ),
        },
    }
    raw["outputs"]["out_binary_masks"][0, 16:32, 20:40] = True
    raw["outputs"]["out_binary_masks"][1, 32:64, 0:40] = True
    result = _normalize_response(raw)
    assert result["frame_index"] == 3
    assert set(result["outputs"].keys()) == {5, 9}
    e5 = result["outputs"][5]
    assert e5["mask"].dtype == np.bool_
    assert e5["mask"].any()
    assert e5["score"] == pytest.approx(0.8)
    # normalized xywh (0.25, 0.25, 0.25, 0.25) -> xyxy in 80x64: (20, 16, 40, 32)
    assert e5["box_xyxy"] == (20, 16, 40, 32)


def test_normalize_response_passes_obj_keyed_through():
    raw_obj_keyed = {
        "frame_index": 7,
        "outputs": {0: {"mask": np.ones((10, 10), dtype=bool), "score": 0.5}},
    }
    result = _normalize_response(raw_obj_keyed)
    assert result == raw_obj_keyed


def test_normalize_response_handles_torch_tensors():
    masks = torch.zeros(1, 16, 24, dtype=torch.bool)
    masks[0, 2:6, 4:10] = True
    raw = {
        "frame_index": 0,
        "outputs": {
            "out_obj_ids": torch.tensor([1], dtype=torch.int64),
            "out_binary_masks": masks,
            "out_probs": torch.tensor([0.7]),
            "out_boxes_xywh": torch.tensor([[0.0, 0.0, 0.5, 0.5]]),
        },
    }
    result = _normalize_response(raw)
    assert 1 in result["outputs"]
    assert isinstance(result["outputs"][1]["mask"], np.ndarray)
    assert result["outputs"][1]["mask"].any()


# ---- End-to-end: Sam3VGBackend + FakeVGPredictor + TextTracker ------------

def test_vg_backend_text_prompt_round_trip(fake_vg: FakeVGPredictor):
    backend = Sam3VGBackend(fake_vg)
    sid = backend.start_session("video.mp4")
    resp = backend.add_text_prompt(sid, frame_idx=0, text="car")
    # Backend normalises to obj-keyed.
    assert isinstance(resp["outputs"], dict)
    assert 0 in resp["outputs"]
    assert resp["outputs"][0]["mask"].any()
    assert resp["outputs"][0]["score"] == pytest.approx(0.9)
    backend.close_session(sid)


def test_vg_backend_propagate_yields_obj_keyed(fake_vg: FakeVGPredictor):
    backend = Sam3VGBackend(fake_vg)
    sid = backend.start_session("video.mp4")
    backend.add_text_prompt(sid, frame_idx=0, text="anything")
    frames = list(backend.propagate(sid))
    assert len(frames) == fake_vg.num_frames
    for fr in frames:
        assert isinstance(fr["outputs"], dict)
        # Real-format keys must NOT leak through.
        assert "out_obj_ids" not in fr["outputs"]
        if fr["outputs"]:
            for oid, entry in fr["outputs"].items():
                assert isinstance(oid, int)
                assert "mask" in entry
                assert isinstance(entry["mask"], np.ndarray)


def test_text_tracker_against_real_format_predictor(fake_vg: FakeVGPredictor):
    backend = Sam3VGBackend(fake_vg)
    tracker = TextTracker(backend)
    with tracker as t:
        t.open("video.mp4")
        seed = t.set_prompt("the red car")
        assert len(seed) == 1
        assert seed[0].mask is not None
        assert seed[0].score == pytest.approx(0.9)
        assert seed[0].label == "the red car"

        result = t.collect(width=fake_vg.W, height=fake_vg.H)
        assert result.num_frames() == fake_vg.num_frames
        assert result.num_objects() == 1


def test_vg_backend_geometric_prompt_uses_field_keyed_translation(fake_vg: FakeVGPredictor):
    backend = Sam3VGBackend(fake_vg)
    sid = backend.start_session("video.mp4")
    resp = backend.add_geometric_prompt(
        sid,
        frame_idx=0,
        obj_id=42,
        bounding_boxes=[[0.25, 0.25, 0.25, 0.25]],
        bounding_box_labels=[1],
    )
    assert 42 in resp["outputs"]
    assert resp["outputs"][42]["mask"].any()


def test_vg_backend_close_session_swallows_errors():
    """If the predictor errors on close, the backend stays silent."""

    class Boom:
        def handle_request(self, req):
            raise RuntimeError("boom")

    backend = Sam3VGBackend(Boom())
    backend.close_session("anything")  # must not raise


def test_manual_tracker_also_works_against_vg_backend(fake_vg: FakeVGPredictor):
    """ManualTracker can still use the VG backend if the user explicitly wires
    them together (legacy path / mixed-mode use). The field-keyed -> obj-keyed
    translation must still apply.
    """
    from ef3_tracking.manual_tracker import ManualTracker, make_box_selection

    backend = Sam3VGBackend(fake_vg)
    tracker = ManualTracker(backend, label="thing")
    with tracker as t:
        t.open("video.mp4")
        t.set_frame_size(fake_vg.W, fake_vg.H)
        seed = t.add_selection(make_box_selection(20, 16, 60, 48, obj_id=0))
        assert len(seed) == 1
        assert seed[0].label == "thing"
        # VG path produced a mask
        assert seed[0].mask is not None
        assert seed[0].mask.any()


def test_predictor_returns_none_does_not_crash():
    """Multi-GPU non-rank-0 ranks return ``frame_idx, None``. The backend must
    cope with that by yielding an empty outputs dict."""
    class NullPred:
        def handle_request(self, req):
            return {"frame_index": 0, "outputs": None}

        def handle_stream_request(self, req):
            yield {"frame_index": 0, "outputs": None}

    backend = Sam3VGBackend(NullPred())
    resp = backend.add_text_prompt("sid", 0, "x")
    assert resp == {"frame_index": 0, "outputs": {}}
    frames = list(backend.propagate("sid"))
    assert frames == [{"frame_index": 0, "outputs": {}}]
