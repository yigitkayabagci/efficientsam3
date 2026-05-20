"""Interactive seed-frame selection + live preview using OpenCV HighGUI.

Designed for the common Orin AGX workflow: plug a monitor in, open the
first frame of an mp4, drag a bounding box with the mouse, hit Enter,
and watch the tracker propagate live.

Mouse bindings
--------------
* **Left click + drag**  -- draw a bounding box around the object
* **Left click (no drag)** -- positive point click (inside the object)
* **Right click**        -- negative point click (background)

Key bindings
------------
* **Enter / Space**      -- confirm the selection and start tracking
* **r**                  -- reset (clear box + clicks)
* **n**                  -- next object id (multi-object tracking)
* **u**                  -- undo the last point
* **b**                  -- clear just the box (keep points)
* **q / Esc**            -- cancel

Headless test entry point
-------------------------
The ``InteractiveSelector`` keeps its event handling pure-Python so
tests can call :meth:`feed_event` directly without needing a real GUI.
The :meth:`select` method is the only path that touches ``cv2.imshow``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .prompts import BoxPrompt, ManualSelection, PointPrompt
from .tracker import TrackedObject
from .visualization import annotate_frame, draw_box, draw_point, palette_color

# A click drag shorter than this is treated as a single click, not a box.
_CLICK_DRAG_THRESHOLD_PX = 5


@dataclass
class _SelectionState:
    obj_id: int = 0
    points: List[PointPrompt] = field(default_factory=list)
    box: Optional[BoxPrompt] = None
    completed: List[ManualSelection] = field(default_factory=list)
    cursor: Optional[Tuple[int, int]] = None
    drag_start: Optional[Tuple[int, int]] = None


class InteractiveSelector:
    """Build one or more ``ManualSelection`` instances by clicking on a frame.

    The class is intentionally split into a pure-logic part (``feed_event``,
    ``current_selection``, ``commit_current_object``) and a GUI part
    (``select``). The first is fully unit-tested without OpenCV; the second
    is a thin loop around ``cv2.imshow``.
    """

    # Mirror the cv2 event ids so we don't need cv2 at import time.
    EVENT_MOUSEMOVE = 0
    EVENT_LBUTTONDOWN = 1
    EVENT_RBUTTONDOWN = 2
    EVENT_LBUTTONUP = 4
    EVENT_RBUTTONUP = 5

    def __init__(self, *, window_name: str = "ef3_select", initial_obj_id: int = 0) -> None:
        self._window_name = window_name
        self._state = _SelectionState(obj_id=initial_obj_id)

    # ----- pure-logic API (testable without cv2) ----------------------------

    def feed_event(self, event: int, x: int, y: int) -> None:
        """Apply a single mouse event to the internal state."""
        if event == self.EVENT_MOUSEMOVE:
            self._state.cursor = (x, y)
            return

        if event == self.EVENT_LBUTTONDOWN:
            self._state.drag_start = (x, y)
            self._state.cursor = (x, y)
            return

        if event == self.EVENT_LBUTTONUP and self._state.drag_start is not None:
            sx, sy = self._state.drag_start
            self._state.drag_start = None
            self._state.cursor = (x, y)
            dx, dy = x - sx, y - sy
            if abs(dx) < _CLICK_DRAG_THRESHOLD_PX and abs(dy) < _CLICK_DRAG_THRESHOLD_PX:
                # Treat as a positive click.
                self._state.points.append(PointPrompt(x=float(x), y=float(y), label=1))
            else:
                x1, x2 = sorted([sx, x])
                y1, y2 = sorted([sy, y])
                # BoxPrompt validates x2>x1 + y2>y1; the drag direction is
                # already normalised above so this can only fail on a perfectly
                # 1-pixel drag, which the click branch already absorbs.
                self._state.box = BoxPrompt(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))
            return

        if event == self.EVENT_RBUTTONDOWN:
            self._state.points.append(PointPrompt(x=float(x), y=float(y), label=0))
            return

    def reset_current(self) -> None:
        self._state.points = []
        self._state.box = None
        self._state.drag_start = None

    def clear_box(self) -> None:
        self._state.box = None

    def undo_last_point(self) -> None:
        if self._state.points:
            self._state.points.pop()

    def next_object(self) -> None:
        """Commit the current selection (if any) and bump ``obj_id``."""
        self.commit_current_object()
        self._state.obj_id += 1

    def commit_current_object(self) -> Optional[ManualSelection]:
        """Move the in-progress selection into ``completed`` if it's valid."""
        sel = self._build_selection()
        if sel is not None:
            self._state.completed.append(sel)
            self._state.points = []
            self._state.box = None
        return sel

    def selections(self) -> List[ManualSelection]:
        """All committed selections plus any in-progress one (if valid)."""
        result = list(self._state.completed)
        current = self._build_selection()
        if current is not None:
            result.append(current)
        return result

    def has_current_selection(self) -> bool:
        return self._build_selection() is not None

    @property
    def current_obj_id(self) -> int:
        return self._state.obj_id

    @property
    def current_points(self) -> Sequence[PointPrompt]:
        return tuple(self._state.points)

    @property
    def current_box(self) -> Optional[BoxPrompt]:
        return self._state.box

    @property
    def cursor(self) -> Optional[Tuple[int, int]]:
        return self._state.cursor

    @property
    def drag_start(self) -> Optional[Tuple[int, int]]:
        return self._state.drag_start

    def render(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Compose the current selection on top of ``frame_rgb`` for display."""
        canvas = frame_rgb.copy()
        # Render committed selections in their colors as faint references.
        for i, sel in enumerate(self._state.completed):
            color = palette_color(sel.obj_id)
            if sel.box is not None:
                canvas = draw_box(
                    canvas,
                    (int(sel.box.x1), int(sel.box.y1), int(sel.box.x2), int(sel.box.y2)),
                    color,
                    thickness=1,
                    label=f"obj {sel.obj_id}",
                )
            for p in sel.points:
                canvas = draw_point(canvas, (p.x, p.y), color, radius=4)

        # In-progress selection in the active color.
        active_color = palette_color(self._state.obj_id)

        # Live drag preview.
        if self._state.drag_start is not None and self._state.cursor is not None:
            sx, sy = self._state.drag_start
            cx, cy = self._state.cursor
            x1, x2 = sorted([sx, cx])
            y1, y2 = sorted([sy, cy])
            if (x2 - x1) >= _CLICK_DRAG_THRESHOLD_PX and (y2 - y1) >= _CLICK_DRAG_THRESHOLD_PX:
                canvas = draw_box(canvas, (x1, y1, x2, y2), active_color, thickness=2)

        # Confirmed box for the active object.
        if self._state.box is not None and self._state.drag_start is None:
            b = self._state.box
            canvas = draw_box(
                canvas,
                (int(b.x1), int(b.y1), int(b.x2), int(b.y2)),
                active_color,
                thickness=2,
                label=f"obj {self._state.obj_id}",
            )

        # Points for the active object: green=positive, red=negative.
        for p in self._state.points:
            color = (60, 220, 60) if p.label == 1 else (220, 60, 60)
            canvas = draw_point(canvas, (p.x, p.y), color, radius=5)

        return canvas

    # ----- GUI loop (only path that needs a display) ------------------------

    def select(self, frame_rgb: np.ndarray) -> List[ManualSelection]:
        """Open a cv2 window and run the event loop until Enter or Esc.

        Returns the list of confirmed selections (empty if the user cancelled).
        """
        try:
            import cv2
        except ImportError as e:
            raise RuntimeError(
                "Interactive selection requires opencv-python (NOT the -headless build)."
            ) from e
        if not hasattr(cv2, "imshow"):
            raise RuntimeError(
                "Installed cv2 has no imshow -- you likely have opencv-python-headless. "
                "Install opencv-python for interactive selection."
            )

        def _mouse_cb(event, x, y, flags, param):
            self.feed_event(event, x, y)

        try:
            cv2.namedWindow(self._window_name)
        except cv2.error as e:
            # Hits when the installed cv2 was built without HighGUI support
            # (opencv-python-headless) or when no display is available.
            raise RuntimeError(
                "Could not open a GUI window. Either you have opencv-python-headless "
                "installed (need opencv-python for interactive mode) or there is no "
                "display attached (DISPLAY env var is unset). "
                "Pass --box / --point instead to skip interactive mode."
            ) from e
        cv2.setMouseCallback(self._window_name, _mouse_cb)
        try:
            while True:
                canvas = self.render(frame_rgb)
                # Bottom-line hint text
                hint = (
                    f"obj {self._state.obj_id} | "
                    f"L-drag=box | L-click=+ pt | R-click=- pt | "
                    f"r=reset b=clear-box u=undo n=next-obj Enter=go Esc=cancel"
                )
                cv2.putText(
                    canvas,
                    hint,
                    (8, canvas.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(self._window_name, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
                key = cv2.waitKey(20) & 0xFF
                if key in (13, 10, ord(" ")):  # Enter / Space
                    self.commit_current_object()
                    if self._state.completed:
                        return list(self._state.completed)
                elif key in (27, ord("q")):
                    return []
                elif key == ord("r"):
                    self.reset_current()
                elif key == ord("b"):
                    self.clear_box()
                elif key == ord("u"):
                    self.undo_last_point()
                elif key == ord("n"):
                    self.next_object()
        finally:
            cv2.destroyWindow(self._window_name)

    # ----- helpers ---------------------------------------------------------

    def _build_selection(self) -> Optional[ManualSelection]:
        has_positive_point = any(p.label == 1 for p in self._state.points)
        if not has_positive_point and self._state.box is None:
            return None
        try:
            return ManualSelection(
                points=list(self._state.points),
                box=self._state.box,
                obj_id=self._state.obj_id,
            )
        except ValueError:
            return None


def show_live_frame(
    frame_rgb: np.ndarray,
    objects: Sequence[TrackedObject],
    *,
    window_name: str = "ef3_track",
    wait_ms: int = 1,
    alpha: float = 0.5,
) -> int:
    """Render ``frame_rgb`` with ``objects`` overlaid and pump the event loop.

    Returns the most recent ``cv2.waitKey`` value so the caller can break out
    of its loop on Esc/q.
    """
    import cv2

    annotated = annotate_frame(frame_rgb, objects, alpha=alpha)
    cv2.imshow(window_name, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    return cv2.waitKey(wait_ms) & 0xFF


def close_window(window_name: str = "ef3_track") -> None:
    try:
        import cv2

        cv2.destroyWindow(window_name)
    except Exception:
        pass
