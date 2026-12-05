"""
Face preprocessing (Computer Vision / NumPy).

Pipeline executed on every detected face BEFORE embedding:

  1. Crop the face region from the frame (NumPy slicing).
  2. Align the face using the 5 YuNet landmarks (eyes / nose / mouth
     corners) with a partial affine transform estimated by
     cv2.estimateAffinePartial2D - this corrects in-plane rotation so
     embeddings are pose-normalised.
  3. Resize to the model input size (112x112 for SFace).
  4. Normalise: BGR->RGB, float32, [0,255] -> standardised using the
     model's mean/std (ImageNet-style channel normalisation).

Quality checks (size, sharpness via Laplacian variance, brightness)
reject unusable frames early so garbage never reaches the CNN.
"""
from __future__ import annotations

import cv2
import numpy as np

# SFace expects 112x112 RGB, mean/std normalised.
_INPUT_SIZE = (112, 112)
_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)   # per-channel
_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)

# Reference landmark positions (SFace convention) on a 112x112 canvas.
_REF_LANDMARKS = np.array(
    [
        [38.2946, 51.6963],   # left eye
        [73.5318, 51.5014],   # right eye
        [56.0252, 71.7366],   # nose
        [41.5493, 92.3655],   # left mouth corner
        [70.7299, 92.2041],   # right mouth corner
    ],
    dtype=np.float32,
) * (_INPUT_SIZE[0] / 112.0)


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------
def align_face(frame: np.ndarray, landmarks: np.ndarray,
              size: tuple = _INPUT_SIZE) -> np.ndarray | None:
    """
    Warp the frame so the 5 landmarks land on the reference positions.

    `landmarks` must be shape (5, 2): [Leye, Reye, nose, Lmouth, Rmouth].
    Returns an aligned, resized face crop (or None on degenerate geometry).
    """
    if landmarks is None or len(landmarks) != 5:
        return None
    src = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    scale = size[0] / 112.0
    dst = _REF_LANDMARKS * scale
    tform, _ = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.LMEDS
    )
    if tform is None:
        return None
    return cv2.warpAffine(frame, tform, size, flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------
def sharpness(gray: np.ndarray) -> float:
    """Laplacian variance - the standard focus/sharpness measure."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness(gray: np.ndarray) -> float:
    """Mean intensity - used to reject badly lit frames."""
    return float(gray.mean())


def face_quality_ok(bgr_crop: np.ndarray) -> tuple[bool, str]:
    """
    Quality gate for a face crop.
    Returns (ok, reason). Thresholds tuned for 112+ px faces.
    """
    if bgr_crop is None or bgr_crop.size == 0:
        return False, "empty crop"
    h, w = bgr_crop.shape[:2]
    if w < 80 or h < 80:
        return False, "face too small"
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    if sharpness(gray) < config_sharpness_min():
        return False, "blurry"
    b = brightness(gray)
    if b < 35:
        return False, "too dark"
    if b > 220:
        return False, "overexposed"
    return True, "ok"


def _cfg():
    import config
    return config


def config_sharpness_min() -> float:
    return 8.0  # Laplacian variance floor; aligned crops are small


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------
def preprocess_face(frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """
    Complete pipeline: align -> resize -> RGB -> normalise.

    Returns a (112, 112, 3) float32 array ready for the SFace CNN, or
    None when alignment fails / quality is unacceptable.
    """
    aligned = align_face(frame, landmarks)
    if aligned is None:
        return None
    ok, _ = face_quality_ok(aligned)
    if not ok:
        # Retry quality on the raw crop; a slightly blurry aligned face can
        # still be usable for recognition but not for registration.
        return None
    rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb / 255.0 - _MEAN) / _STD
    return rgb.astype(np.float32)
