"""
Liveness / anti-spoofing module.

Two complementary defenses, both implemented honestly as heuristics (no
depth sensor or IR camera is assumed):

1. PASSIVE per-frame analysis (single frame):
   - Texture sharpness: a real face held at arm's length has richer
     micro-texture than a printed photo or a paused video frame
     (Laplacian variance).
   - Colour variance across the face region: screens/prints flatten the
     natural skin-tone variance (NumPy channel standard deviations).

2. ACTIVE micro-motion analysis (sequence of frames):
   - The 5 landmark positions are tracked over LIVENESS_MOTION_FRAMES.
     A live person micro-moves (breathing, head sway, eye motion);
     a static photo shows near-zero landmark displacement variance.
   - This also defeats holding a photo in front of the camera.

Known limits (documented, not hidden): a replayed VIDEO of the enrolled
person passes motion checks. Production systems pair this with depth
cameras or challenge-response prompts. The video case is mitigated by
requiring simultaneous texture + motion evidence and by the recognition
threshold itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

import config


@dataclass
class LivenessState:
    """Rolling state kept across frames of the live loop."""
    landmark_history: list = field(default_factory=list)
    frame_count: int = 0
    texture_ok: bool = False
    motion_std: float = 0.0
    color_std: float = 0.0


class LivenessChecker:
    """Stateful checker - feed it consecutive frames."""

    def __init__(self):
        self.state = LivenessState()

    def reset(self) -> None:
        self.state = LivenessState()

    # ------------------------------------------------------------------
    # Passive checks (one frame)
    # ------------------------------------------------------------------
    @staticmethod
    def texture_score(face_crop_bgr: np.ndarray) -> float:
        """Laplacian variance of the face crop (higher = more texture)."""
        gray = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def color_variance(face_crop_bgr: np.ndarray) -> float:
        """Mean per-channel std of the skin region (screens flatten this)."""
        f = face_crop_bgr.astype(np.float32)
        return float(np.mean([f[:, :, c].std() for c in range(3)]))

    # ------------------------------------------------------------------
    # Active motion analysis
    # ------------------------------------------------------------------
    def observe(self, frame: np.ndarray, landmarks: np.ndarray) -> None:
        """Record one frame's landmarks + passive scores."""
        x, y = landmarks[0], landmarks[3]           # eye + mouth landmarks
        eye_dist = float(np.linalg.norm(landmarks[1] - landmarks[0]))
        mouth_dist = float(np.linalg.norm(landmarks[3] - landmarks[4]))
        centre = (landmarks[0] + landmarks[1] + landmarks[2] +
                  landmarks[3] + landmarks[4]) / 5.0
        self.state.landmark_history.append(
            [centre[0], centre[1], eye_dist, mouth_dist]
        )
        if len(self.state.landmark_history) > config.LIVENESS_MOTION_FRAMES:
            self.state.landmark_history.pop(0)

        h, w = frame.shape[:2]
        xs = [int(max(0, min(w - 1, p[0]))) for p in landmarks]
        ys = [int(max(0, min(h - 1, p[1]))) for p in landmarks]
        x0, x1 = max(0, min(xs) - 10), min(w, max(xs) + 10)
        y0, y1 = max(0, min(ys) - 10), min(h, max(ys) + 10)
        crop = frame[y0:y1, x0:x1]
        if crop.size:
            self.state.texture_ok = (
                self.texture_score(crop) >= config.LIVENESS_LAPLACIAN_VAR_MIN
            )
            self.state.color_std = self.color_variance(crop)

    def motion_evidence(self) -> float:
        """
        Std-dev of the normalised landmark features across the history
        window. Live faces produce values well above LIVENESS_MOTION_MIN_STD;
        a printed photo held still stays near zero.
        """
        hist = np.array(self.state.landmark_history, dtype=np.float32)
        if len(hist) < 6:
            return 0.0
        # normalise by current scale so distance from camera doesn't matter
        scale = max(hist[:, 2].mean(), 1e-6)
        normed = hist / scale
        return float(np.std(normed[:, :2], axis=0).mean())

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------
    def verdict(self) -> tuple[bool, str, dict]:
        """
        Returns (is_live, reason, metrics) once enough frames were seen.
        Requires BOTH passive texture/colour evidence AND micro-motion.
        """
        m = {
            "motion_std": round(self.motion_evidence(), 4),
            "color_std": round(self.state.color_std, 2),
            "frames_seen": len(self.state.landmark_history),
        }
        if len(self.state.landmark_history) < 6:
            return False, "insufficient_frames", m
        if m["motion_std"] < config.LIVENESS_MOTION_MIN_STD:
            return False, "no_motion_static_photo_suspected", m
        if m["color_std"] < config.LIVENESS_COLOR_MIN_STD:
            return False, "flat_colours_print_or_screen_suspected", m
        if not self.state.texture_ok:
            return False, "low_texture_replay_suspected", m
        return True, "live", m
