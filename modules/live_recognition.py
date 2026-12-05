"""
Live recognition engine (the heart of the system).

Runs the full pipeline on every webcam frame:

    detect (YuNet CNN)
      -> preprocess (align + normalise, NumPy)
      -> embed (SFace CNN, 128-d)
      -> match (cosine similarity vs enrolled gallery, ML threshold)
      -> liveness (texture + micro-motion anti-spoofing)
      -> attendance state machine (check-in / check-out)

The class is UI-agnostic: the Streamlit app supplies a frame generator
and receives events via a callback, so the same engine can also run
head-less (e.g. on a Raspberry Pi kiosk).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

import config
from database.db_connection import Database
from modules import attendance
from modules.face_detection import get_detector, draw_faces
from modules.face_recognition import get_recognizer
from modules.liveness_detection import LivenessChecker
from modules.reports import recognition_metrics


@dataclass
class LoopEvent:
    """Emitted after every frame (consumed by the UI / logging layer)."""
    frame_annotated: np.ndarray
    label: str
    status: str                  # "detecting" | "recognized" | "unknown" |
                                # "liveness_fail" | "cooldown" | "done"
    employee_code: str = ""
    employee_name: str = ""
    similarity: float = 0.0
    message: str = ""
    progress: float = 0.0       # liveness gathering progress 0-1
    metrics: dict = field(default_factory=dict)


class LiveRecognitionEngine:
    """Stateful live-loop controller."""

    def __init__(self, threshold: float | None = None):
        self.detector = get_detector()
        self.recognizer = get_recognizer()
        self.liveness = LivenessChecker()
        self.threshold = threshold  # None -> config default
        # anti-spam: minimum seconds between two attendance actions
        # for the same person
        self._last_action: dict[int, float] = {}
        self._cooldown_seconds = 30.0

    def reset(self):
        self.liveness.reset()
        self._last_action.clear()

    # ------------------------------------------------------------------
    def process_frame(self, frame: np.ndarray) -> LoopEvent:
        """Run the pipeline on one BGR frame and return a UI event."""
        faces = self.detector.detect(frame)

        if not faces:
            self.liveness.reset()
            return LoopEvent(
                draw_faces(frame, [], "Scanning..."), "Scanning...", "detecting"
            )

        # only the largest face drives attendance
        f = max(faces, key=lambda d: d.bbox[2] * d.bbox[3])
        face_label = "Face detected"

        # --- 1. embedding ---------------------------------------------
        embedding = self.recognizer.get_embedding(frame, f)
        if embedding is None:
            return LoopEvent(
                draw_faces(frame, [f], "Poor quality", (200, 160, 60)),
                "Poor quality", "detecting",
                message="Improve lighting / move closer.",
            )

        # --- 2. liveness evidence is always being gathered -------------
        self.liveness.observe(frame, f.landmarks)
        prog = min(1.0, len(self.liveness.state.landmark_history)
                   / config.LIVENESS_MOTION_FRAMES)

        # --- 3. identification -----------------------------------------
        result = self.recognizer.identify(embedding, self.threshold)

        if not result.matched:
            face_label = "Unknown Person - Access Denied"
            self._log(None, "unknown", result.similarity, None, embedding)
            return LoopEvent(
                draw_faces(frame, [f], face_label, (80, 80, 220)),
                face_label, "unknown", similarity=result.similarity,
                progress=prog,
                message="This face is not registered in the system.",
            )

        # --- 4. liveness gate before any attendance action --------------
        live, reason, metrics = self.liveness.verdict()
        if not live:
            if reason == "insufficient_frames":
                # still gathering liveness evidence - show progress, no action
                face_label = f"{result.name} - verifying liveness..."
                return LoopEvent(
                    draw_faces(frame, [f], face_label, (60, 130, 255)),
                    f"Recognized: {result.name}", "detecting",
                    employee_code=result.employee_code,
                    employee_name=result.name,
                    similarity=result.similarity, progress=prog,
                    message="Gathering liveness evidence - hold still, "
                            "look natural.",
                )
            self._log(result.employee_db_id, "liveness_fail",
                      result.similarity, 0, embedding)
            return LoopEvent(
                draw_faces(frame, [f], "Liveness check failed",
                           (200, 80, 80)),
                "Liveness check failed", "liveness_fail",
                employee_code=result.employee_code,
                employee_name=result.name, similarity=result.similarity,
                progress=prog, metrics=metrics,
                message=f"Anti-spoofing: {reason.replace('_', ' ')}",
            )

        # --- 5. cooldown guard -----------------------------------------
        now = time.time()
        last = self._last_action.get(result.employee_db_id, 0.0)
        if now - last < self._cooldown_seconds:
            state = attendance.get_status(result.employee_db_id)
            face_label = f"{result.name} ({result.employee_code}) - {state['state'].replace('_', ' ')}"
            return LoopEvent(
                draw_faces(frame, [f], face_label),
                f"Recognized: {result.name}", "cooldown",
                employee_code=result.employee_code,
                employee_name=result.name,
                similarity=result.similarity, progress=1.0,
                message="Recognition already processed - please wait.",
            )

        # --- 6. attendance state machine --------------------------------
        action = attendance.process_recognition(result.employee_db_id)
        self._last_action[result.employee_db_id] = now
        self._log(
            result.employee_db_id,
            action["action"] if action["action"] in ("check_in", "check_out")
            else "recognized",
            result.similarity, 1, embedding,
        )
        face_label = (
            f"{result.name} ({result.employee_code}) "
            f"[{action['action'].replace('_', ' ').upper()}]"
        )
        return LoopEvent(
            draw_faces(frame, [f], face_label),
            f"Recognized: {result.name} ({result.employee_code})",
            action["action"],
            employee_code=result.employee_code,
            employee_name=result.name,
            similarity=result.similarity, progress=1.0,
            message=action.get("message", ""),
        )

    # ------------------------------------------------------------------
    def _log(self, emp_id, event, similarity, liveness, embedding):
        try:
            Database.execute(
                "INSERT INTO recognition_logs "
                "(employee_fk, event_type, similarity, liveness_ok) "
                "VALUES (?, ?, ?, ?)",
                (emp_id, event,
                 round(float(similarity), 4) if similarity else None,
                 liveness),
            )
        except Exception:
            pass  # logging must never break the live loop


# ---------------------------------------------------------------------------
# Headless runner (used by tests and the kiosk mode)
# ---------------------------------------------------------------------------
def run_headless(frame_source, max_seconds: int = 30,
                 on_event: Optional[Callable[[LoopEvent], None]] = None,
                 stop_when_done: bool = True) -> list[LoopEvent]:
    """
    Drive the engine from any iterable of frames. Auto-stops after
    `max_seconds` of wall time or, when `stop_when_done`, after the first
    successful check-in/check-out.
    """
    engine = LiveRecognitionEngine()
    engine.recognizer.reload_gallery()
    events: list[LoopEvent] = []
    t0 = time.time()
    for frame in frame_source:
        ev = engine.process_frame(frame)
        events.append(ev)
        if on_event:
            on_event(ev)
        if stop_when_done and ev.status in ("check_in", "check_out"):
            break
        if time.time() - t0 > max_seconds:
            break
    return events
