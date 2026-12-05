"""
Face detection module.

Primary engine: **YuNet** - a lightweight CNN face detector shipped by the
official OpenCV Zoo as an ONNX model. It runs through cv2.FaceDetectorYN
(OpenCV DNN / onnxruntime under the hood) at real-time speed on a laptop
CPU and returns a bounding box plus **5 landmarks** (eyes, nose tip, mouth
corners) plus a confidence score.

Fallback engine: OpenCV's classic Haar cascade (viola-jones) when the YuNet
ONNX file is missing. Detected faces without landmarks fall back to a
geometry-based landmark estimate so the rest of the pipeline still works.

Model download (one-time):
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
  -> save as models/face_detection_yunet_2023mar.onnx
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

import config


@dataclass
class DetectedFace:
    """One face found in a frame."""
    bbox: tuple[int, int, int, int]          # x, y, w, h in pixels
    landmarks: np.ndarray                    # (5, 2) xy
    score: float                             # detector confidence
    row: np.ndarray = None                   # raw 15-elem YuNet row
                                              # (needed by alignCrop)


# ---------------------------------------------------------------------------
# YuNet detector
# ---------------------------------------------------------------------------
class YuNetDetector:
    """Thin wrapper over cv2.FaceDetectorYN with automatic resizing."""

    def __init__(self, model_path=None, score_threshold=None):
        path = str(model_path or config.YUNET_MODEL_PATH)
        self._detector = cv2.FaceDetectorYN.create(
            path, "", (320, 320), 0.6 if score_threshold is None else score_threshold
        )
        self._detector.setScoreThreshold(config.DETECTION_SCORE_THRESHOLD)

    def detect(self, frame: np.ndarray) -> list[DetectedFace]:
        h, w = frame.shape[:2]
        self._detector.setInputSize((w, h))
        result = self._detector.detect(frame)
        faces = []
        if result[1] is None:
            return faces
        for row in result[1]:
            r = np.array(row, dtype=np.float32)
            x, y, fw, fh = [int(v) for v in r[:4]]
            score = float(r[-1])
            if fw < config.MIN_FACE_SIZE_PX or fh < config.MIN_FACE_SIZE_PX:
                continue
            lms = r[4:14].reshape(5, 2)
            faces.append(DetectedFace((x, y, fw, fh), lms, score, r))
        return faces


# ---------------------------------------------------------------------------
# Haar cascade fallback
# ---------------------------------------------------------------------------
class HaarDetector:
    """Viola-Jones cascade fallback (no landmarks; estimated instead)."""

    def __init__(self):
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    @staticmethod
    def _estimate_landmarks(x: int, y: int, w: int, h: int) -> np.ndarray:
        """Approximate the 5 landmarks from canonical face geometry."""
        cx = x + w / 2.0
        return np.array(
            [
                [x + 0.31 * w, y + 0.40 * h],   # left eye
                [x + 0.69 * w, y + 0.40 * h],   # right eye
                [cx, y + 0.62 * h],             # nose tip
                [x + 0.36 * w, y + 0.78 * h],   # left mouth corner
                [x + 0.64 * w, y + 0.78 * h],   # right mouth corner
            ],
            dtype=np.float32,
        )

    def detect(self, frame: np.ndarray) -> list[DetectedFace]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        rects = self._cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=6,
            minSize=(config.MIN_FACE_SIZE_PX, config.MIN_FACE_SIZE_PX)
        )
        faces = []
        for (x, y, w, h) in rects:
            lms = self._estimate_landmarks(int(x), int(y), int(w), int(h))
            # build a synthetic YuNet-style row so alignCrop works
            row = np.array(
                [x, y, w, h] + list(lms.flatten()) + [0.9],
                dtype=np.float32)
            faces.append(DetectedFace((int(x), int(y), int(w), int(h)),
                                      lms, 0.9, row))
        return faces


# ---------------------------------------------------------------------------
# Detector factory
# ---------------------------------------------------------------------------
_detector: Optional[YuNetDetector] = None


def get_detector():
    """Return the singleton detector (YuNet if available, else Haar)."""
    global _detector
    if _detector is not None:
        return _detector
    if config.YUNET_MODEL_PATH.exists():
        try:
            _detector = YuNetDetector()
            return _detector
        except cv2.error:
            pass
    _detector = HaarDetector()
    return _detector


def draw_faces(frame: np.ndarray, faces: list[DetectedFace],
               label: str = "", color=(80, 200, 120)) -> np.ndarray:
    """Annotate a frame with boxes, landmarks and a status label."""
    out = frame.copy()
    for f in faces:
        x, y, w, h = f.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        for (lx, ly) in f.landmarks.astype(int):
            cv2.circle(out, (int(lx), int(ly)), 2, (60, 130, 255), -1)
        if label:
            ty = max(y - 8, 18)
            cv2.rectangle(out, (x, ty - 20), (x + 8 * max(len(label), 10), ty + 4),
                          color, -1)
            cv2.putText(out, label, (x + 4, ty - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                        cv2.LINE_AA)
    return out
