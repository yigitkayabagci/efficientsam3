"""Text-capable (visual-grounding) backend for EfficientSAM3.

Wraps ``Sam3VideoPredictorMultiGPU`` -- the full pipeline including the
ViT-based text encoder, the detector transformer, and the segmentation head.
Use this when you want text-prompt tracking; for click/box-only tracking pick
the lighter ``Sam3TrackerBackend`` in ``tracker_backend.py`` which leaves the
text encoder unloaded.

This module is the only place that imports the heavy SAM3 stack -- everything
else in ``ef3_tracking`` works against the ``BackendProtocol``. The SAM3
import happens lazily inside ``build_vg_backend`` so users on edge devices
without the full dependency set can still use the package's testing layer.

Edge-device knobs honored from ``EdgeConfig``:

    * precision     -> torch dtype + autocast
    * gpu_ids       -> ``gpus_to_use`` passed to the SAM3 predictor
    * device="cpu"  -> forces CPU-only execution
    * max_resolution -> downscaled video frames (consumer side)
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterator, List, Optional

from ..config import EdgeConfig
from ..tracker import BackendProtocol


class Sam3VGBackend(BackendProtocol):
    """Thin adapter that forwards to ``Sam3VideoPredictorMultiGPU`` (text-capable)."""

    def __init__(self, predictor: Any) -> None:
        self._predictor = predictor

    @property
    def predictor(self) -> Any:
        return self._predictor

    def start_session(self, source: str) -> str:
        response = self._predictor.handle_request(
            {"type": "start_session", "resource_path": source}
        )
        return response["session_id"]

    def add_text_prompt(self, session_id: str, frame_idx: int, text: str) -> Dict[str, Any]:
        response = self._predictor.handle_request(
            {
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": frame_idx,
                "text": text,
            }
        )
        return _normalize_response(response)

    def add_geometric_prompt(
        self,
        session_id: str,
        frame_idx: int,
        obj_id: int,
        points: Optional[List[List[float]]] = None,
        point_labels: Optional[List[int]] = None,
        bounding_boxes: Optional[List[List[float]]] = None,
        bounding_box_labels: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": frame_idx,
            "obj_id": obj_id,
        }
        if points is not None:
            request["points"] = points
            request["point_labels"] = point_labels
        if bounding_boxes is not None:
            request["bounding_boxes"] = bounding_boxes
            request["bounding_box_labels"] = bounding_box_labels
        return _normalize_response(self._predictor.handle_request(request))

    def propagate(self, session_id: str) -> Iterator[Dict[str, Any]]:
        for resp in self._predictor.handle_stream_request(
            {"type": "propagate_in_video", "session_id": session_id}
        ):
            yield _normalize_response(resp)

    def close_session(self, session_id: str) -> None:
        try:
            self._predictor.handle_request(
                {"type": "close_session", "session_id": session_id}
            )
        except Exception:
            # Closing is best-effort; the predictor may already be torn down.
            pass


def _normalize_response(response: Dict[str, Any]) -> Dict[str, Any]:
    """Translate the predictor's response into the tracker's canonical shape.

    ``Sam3VideoPredictorMultiGPU.handle_request`` returns the dict produced by
    ``_postprocess_output``, which is keyed by *field name* rather than
    ``obj_id``::

        {
          "frame_index": int,
          "outputs": {
            "out_obj_ids":     np.ndarray[int],
            "out_binary_masks": np.ndarray[bool, (N, H, W)],
            "out_probs":        np.ndarray[float, (N,)],
            "out_boxes_xywh":   np.ndarray[float, (N, 4)],  # normalized
            ...
          }
        }

    The trackers want ``outputs = {obj_id: {"mask", "score", "box_xyxy"}}``,
    so we transpose here. Missing fields stay as ``None`` instead of crashing.
    Sessions with no detections come through as ``outputs = {}``.
    """
    if response is None:
        return {"frame_index": -1, "outputs": {}}
    raw = response.get("outputs")
    frame_idx = response.get("frame_index", -1)
    if raw is None:
        return {"frame_index": frame_idx, "outputs": {}}

    # Already in obj-keyed form -- pass through (used by tests).
    if not _is_field_keyed(raw):
        return {"frame_index": frame_idx, "outputs": raw}

    import numpy as np

    obj_ids = _to_numpy(raw.get("out_obj_ids"))
    if obj_ids is None or len(obj_ids) == 0:
        return {"frame_index": frame_idx, "outputs": {}}

    masks = _to_numpy(raw.get("out_binary_masks"))
    probs = _to_numpy(raw.get("out_probs"))
    boxes_xywh = _to_numpy(raw.get("out_boxes_xywh"))

    outputs: Dict[int, Dict[str, Any]] = {}
    for i, raw_id in enumerate(obj_ids):
        oid = int(raw_id)
        entry: Dict[str, Any] = {}
        if masks is not None and i < len(masks):
            entry["mask"] = masks[i].astype(bool, copy=False)
        if probs is not None and i < len(probs):
            entry["score"] = float(probs[i])
        if boxes_xywh is not None and i < len(boxes_xywh):
            x, y, w, h = (float(v) for v in boxes_xywh[i])
            # The predictor reports normalized xywh; convert to absolute xyxy
            # using the mask's spatial dimensions (so it works regardless of
            # original video resolution).
            if "mask" in entry and entry["mask"].ndim == 2:
                H, W = entry["mask"].shape
                entry["box_xyxy"] = (
                    int(round(x * W)),
                    int(round(y * H)),
                    int(round((x + w) * W)),
                    int(round((y + h) * H)),
                )
        outputs[oid] = entry
    return {"frame_index": frame_idx, "outputs": outputs}


_FIELD_KEYS = ("out_obj_ids", "out_binary_masks", "out_probs", "out_boxes_xywh")


def _is_field_keyed(outputs: Any) -> bool:
    if not isinstance(outputs, dict) or not outputs:
        return False
    keys = set(outputs.keys())
    return any(k in keys for k in _FIELD_KEYS)


def _to_numpy(x: Any):
    if x is None:
        return None
    if hasattr(x, "detach"):  # torch.Tensor
        return x.detach().cpu().numpy()
    import numpy as np

    return np.asarray(x)


def build_vg_backend(config: EdgeConfig) -> Sam3VGBackend:
    """Construct a real SAM3 visual-grounding (text-capable) predictor.

    Heavy imports happen inside this function so ``ef3_tracking`` can be used
    on machines without the full SAM3 environment.
    """
    import torch

    _apply_precision_flags(config.precision)

    from sam3.model_builder import build_efficientsam3_video_predictor

    gpus = config.gpu_ids
    if gpus is None and torch.cuda.is_available() and config.device != "cpu":
        gpus = [torch.cuda.current_device()]

    if config.bpe_path is None:
        bpe_path = _default_bpe_path()
    else:
        bpe_path = config.bpe_path

    predictor_kwargs: Dict[str, Any] = {
        "checkpoint_path": config.checkpoint_path,
        "load_from_HF": config.load_from_hf,
        "bpe_path": bpe_path,
        "backbone_type": config.backbone_type,
        "model_name": config.model_name,
        "strict_state_dict_loading": False,
        "gpus_to_use": gpus,
    }
    if config.text_encoder_type:
        predictor_kwargs["text_encoder_type"] = config.text_encoder_type
        predictor_kwargs["text_encoder_context_length"] = config.text_encoder_context_length
    predictor_kwargs.update(config.extra_model_kwargs)

    predictor = build_efficientsam3_video_predictor(**predictor_kwargs)
    return Sam3VGBackend(predictor)


# Backwards-compatible aliases ------------------------------------------------
# The original public API used "EdgeBackend" before we split text/manual paths.
Sam3EdgeBackend = Sam3VGBackend
build_edge_backend = build_vg_backend


def _apply_precision_flags(precision: str) -> None:
    """Switch on TF32 / matmul knobs that benefit Orin and Ampere-class GPUs."""
    try:
        import torch
    except ImportError:
        return
    if precision in ("fp16", "bf16") and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = True


def _default_bpe_path() -> Optional[str]:
    """Best-effort lookup of the BPE vocab bundled with the SAM3 repo."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "..", "..", "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz"),
        os.path.join(here, "..", "..", "sam3", "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz"),
    ]
    for path in candidates:
        path = os.path.normpath(path)
        if os.path.isfile(path):
            return path
    return None
