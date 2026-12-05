"""
Embedding maths (pure NumPy).

SFace maps every aligned face to a 128-dimensional unit hypersphere point.
Identity is decided by cosine similarity between the probe embedding and
the enrolled templates:

    cos(A, B) = (A . B) / (||A|| * ||B||)

Because the vectors are L2-normalised, the dot product alone equals the
cosine similarity, which makes batch comparison a single matrix
multiplication - this is where NumPy does the heavy lifting.

Also provides:
  - l2_normalise          : scale a vector to unit length
  - average_template      : centroid of an employee's N enrolment shots
  - best_match            : argmax search over all enrolled templates
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def l2_normalise(vec: np.ndarray) -> np.ndarray:
    """Scale to unit length; zero-vectors are returned unchanged."""
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec
    return vec / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors in [-1, 1]."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def average_template(embeddings: list[np.ndarray]) -> Optional[np.ndarray]:
    """
    Compute the mean embedding (class centroid) from several enrolment
    images, then re-normalise. Averaging reduces noise from any single
    capture (a classic ML ensemble trick).
    """
    if not embeddings:
        return None
    mat = np.vstack([l2_normalise(e) for e in embeddings])
    return l2_normalise(mat.mean(axis=0))


def similarity_matrix(probe: np.ndarray,
                      gallery: np.ndarray) -> np.ndarray:
    """
    Cosine similarities of one probe against a gallery of shape (N, 128).
    Both are L2-normalised first, so this is a single matmul.
    """
    gallery = np.atleast_2d(np.asarray(gallery, dtype=np.float32))
    g = gallery / np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True),
                             1e-9)
    p = l2_normalise(probe)
    return g @ p  # (N,)


def best_match(probe: np.ndarray, gallery: np.ndarray,
               threshold: float) -> tuple[Optional[int], float]:
    """
    Nearest-neighbour identification with a verification threshold.

    Parameters
    ----------
    probe   : 128-d embedding of the face seen by the camera.
    gallery : (N, 128) matrix of enrolled embeddings.
    threshold : minimum cosine similarity to accept.

    Returns
    -------
    (gallery_index, similarity) - index is None when no row reaches
    the threshold (i.e. "Unknown Person").
    """
    if gallery is None or len(gallery) == 0:
        return None, 0.0
    sims = similarity_matrix(probe, gallery)
    idx = int(np.argmax(sims))
    score = float(sims[idx])
    if score < threshold:
        return None, score
    return idx, score
