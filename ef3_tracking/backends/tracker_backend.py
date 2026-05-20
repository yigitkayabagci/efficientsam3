"""SAM2-style pure-manual backend.

Builds an EfficientSAM3 *tracker-only* model: vision backbone +
``Sam3TrackerPredictor``. No text encoder is kept in memory after the
checkpoint loads, no detector / segmentation transformer, no language
backbone forwards.

This is the right backend when the user only ever interacts via clicks and
boxes (SAM2 use case). On Orin AGX it frees roughly:

    * MobileCLIP-S0 student text encoder (~13M params, ~26MB fp16)
    * Full SAM3 detector transformer + maskformer head + geometry encoder
      (significantly more -- on the order of 50-100MB fp16 depending on
      checkpoint).

The builder lazily imports the SAM3 stack so the module is importable in
test-only environments.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from ..config import EdgeConfig
from ..tracker import BackendProtocol


class Sam3TrackerBackend(BackendProtocol):
    """Wraps a `Sam3TrackerPredictor` (SAM2-style tracker) as a backend.

    ``add_text_prompt`` raises ``NotImplementedError`` -- this backend literally
    has no text encoder loaded.
    """

    def __init__(self, predictor: Any) -> None:
        self._predictor = predictor
        self._sessions: Dict[str, dict] = {}
        self._sources: Dict[str, str] = {}
        # First frame_idx that received a prompt -- the propagation anchor.
        self._seed_frames: Dict[str, int] = {}

    @property
    def predictor(self) -> Any:
        return self._predictor

    def start_session(self, source: str) -> str:
        state = self._predictor.init_state(video_path=source)
        sid = str(uuid.uuid4())
        self._sessions[sid] = state
        self._sources[sid] = source
        return sid

    def add_text_prompt(self, session_id: str, frame_idx: int, text: str) -> Dict[str, Any]:
        raise NotImplementedError(
            "Sam3TrackerBackend has no text encoder. Use Sam3VGBackend (or "
            "build_text_backend) if you need text-prompted tracking."
        )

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
        state = self._get_session(session_id)

        import torch  # local; SAM3 backend is lazy

        # Convert normalized xywh -> normalized xyxy for the tracker API.
        box_xyxy = None
        if bounding_boxes:
            bx, by, bw, bh = bounding_boxes[0]
            box_xyxy = torch.tensor(
                [bx, by, bx + bw, by + bh], dtype=torch.float32
            )

        # Points come in absolute pixel coords from the manual tracker; the
        # underlying API takes either rel or absolute. We pass rel coords
        # against the *video* resolution stored on the state.
        points_tensor = None
        labels_tensor = None
        if points:
            video_h = state["video_height"]
            video_w = state["video_width"]
            pts = np.asarray(points, dtype=np.float32)
            pts[:, 0] /= float(video_w)
            pts[:, 1] /= float(video_h)
            points_tensor = torch.tensor(pts, dtype=torch.float32)
            labels_tensor = torch.tensor(
                point_labels or [1] * len(points), dtype=torch.int32
            )

        frame_idx_out, obj_ids, _low_res_masks, video_res_masks = (
            self._predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                points=points_tensor,
                labels=labels_tensor,
                box=box_xyxy,
                rel_coordinates=True,
                clear_old_points=True,
            )
        )
        # Remember the earliest seed frame so propagate() can anchor on it.
        existing = self._seed_frames.get(session_id)
        self._seed_frames[session_id] = (
            int(frame_idx) if existing is None else min(existing, int(frame_idx))
        )
        outputs = self._format_outputs(obj_ids, video_res_masks)
        return {"frame_index": int(frame_idx_out), "outputs": outputs}

    def propagate(self, session_id: str) -> Iterator[Dict[str, Any]]:
        """Propagate forward from the seed, then reverse back to frame 0.

        ``Sam3TrackerPredictor.propagate_in_video`` is inclusive of its
        ``start_frame_idx``, so we emit:

            * forward:  [seed, seed+1, ..., num_frames-1]   (seed included)
            * reverse:  [seed-1, seed-2, ..., 0]            (seed skipped)

        which yields every frame exactly once and matches the demo notebook's
        ``propagate_preflight=True`` semantics on the first call.
        """
        state = self._get_session(session_id)
        num_frames = int(state["num_frames"])
        seed = self._seed_frames.get(session_id, 0)

        # Forward pass: [seed, num_frames - 1].
        for frame_idx, obj_ids, _lr, video_res_masks, _scores in self._predictor.propagate_in_video(
            inference_state=state,
            start_frame_idx=seed,
            max_frame_num_to_track=num_frames,
            reverse=False,
            propagate_preflight=True,
        ):
            yield {
                "frame_index": int(frame_idx),
                "outputs": self._format_outputs(obj_ids, video_res_masks),
            }

        # Reverse pass only if we didn't already cover the start: [seed-1, ..., 0].
        if seed > 0:
            for frame_idx, obj_ids, _lr, video_res_masks, _scores in self._predictor.propagate_in_video(
                inference_state=state,
                start_frame_idx=seed - 1,
                max_frame_num_to_track=seed,
                reverse=True,
                propagate_preflight=False,  # already consolidated in forward pass
            ):
                yield {
                    "frame_index": int(frame_idx),
                    "outputs": self._format_outputs(obj_ids, video_res_masks),
                }

    def close_session(self, session_id: str) -> None:
        state = self._sessions.pop(session_id, None)
        self._sources.pop(session_id, None)
        self._seed_frames.pop(session_id, None)
        if state is not None:
            # Sam3TrackerPredictor has no reset_state; clearing points is the
            # closest equivalent and is safe to skip on errors.
            clearer = getattr(self._predictor, "clear_all_points_in_video", None)
            if clearer is not None:
                try:
                    clearer(state)
                except Exception:
                    pass
            del state

    def _get_session(self, session_id: str) -> dict:
        state = self._sessions.get(session_id)
        if state is None:
            raise RuntimeError(f"unknown session: {session_id}")
        return state

    @staticmethod
    def _format_outputs(obj_ids: List[int], video_res_masks) -> Dict[int, Dict[str, Any]]:
        outputs: Dict[int, Dict[str, Any]] = {}
        if video_res_masks is None or len(video_res_masks) == 0:
            return outputs
        for i, oid in enumerate(obj_ids):
            mask_tensor = video_res_masks[i]
            # video_res_masks shape: (N, 1, H, W) score logits
            mask_np = (mask_tensor.squeeze(0) > 0.0).detach().cpu().numpy().astype(bool)
            outputs[int(oid)] = {"mask": mask_np, "score": 1.0}
        return outputs


def build_tracker_backend(config: EdgeConfig) -> Sam3TrackerBackend:
    """Construct a manual-only edge backend.

    Strategy: build the full EfficientSAM3 video model so the existing
    checkpoint loader can map weights without key surgery, then pull out the
    tracker + vision backbone and drop everything else (text encoder, detector
    transformer, segmentation head, geometry encoder). The freed parameters
    stay deallocated -- they're not referenced by the returned predictor.
    """
    import gc

    import torch

    _apply_precision_flags(config.precision)

    from sam3.model_builder import build_efficientsam3_video_model

    bpe_path = config.bpe_path or _default_bpe_path()
    builder_kwargs: Dict[str, Any] = {
        "checkpoint_path": config.checkpoint_path,
        "load_from_HF": config.load_from_hf,
        "bpe_path": bpe_path,
        "backbone_type": config.backbone_type,
        "model_name": config.model_name,
        "strict_state_dict_loading": False,
    }
    if config.text_encoder_type:
        # Loading the lightest text encoder available makes the load step the
        # cheapest path; we drop it immediately after.
        builder_kwargs["text_encoder_type"] = config.text_encoder_type
        builder_kwargs["text_encoder_context_length"] = config.text_encoder_context_length
    builder_kwargs.update(config.extra_model_kwargs)

    full_model = build_efficientsam3_video_model(**builder_kwargs)

    # The pattern from `efficientsam3_for_sam2_video_task_example.ipynb`:
    # share the detector's vision backbone with the tracker.
    tracker = full_model.tracker
    tracker.backbone = full_model.detector.backbone

    # Drop the text encoder so MobileCLIP weights free up.
    if hasattr(tracker.backbone, "language_backbone"):
        tracker.backbone.language_backbone = None
    # Drop the rest of the detector path -- not used by the tracker-only API.
    try:
        del full_model.detector
    except AttributeError:
        pass
    del full_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return Sam3TrackerBackend(tracker)


def _apply_precision_flags(precision: str) -> None:
    try:
        import torch
    except ImportError:
        return
    if precision in ("fp16", "bf16") and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = True


def _default_bpe_path() -> Optional[str]:
    import os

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
