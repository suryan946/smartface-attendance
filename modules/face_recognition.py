"""
Face recognition module (Deep Learning + Machine Learning).

Deep learning: the **SFace** CNN from the official OpenCV Zoo runs
through cv.FaceRecognizerSF (OpenCV DNN) - the model's own official
wrapper. It maps each aligned 112x112 face to a **128-dimensional
embedding** (a numeric "face fingerprint"). Alignment is done by the
model's `alignCrop` using the 5 YuNet landmarks, exactly as validated
by the OpenCV team.

Machine learning: identification is a nearest-neighbour search over the
enrolled template gallery using cosine similarity with the verified
threshold 0.363 published for SFace. Embeddings are decrypted from the
database only in memory.

Model download (one-time):
  https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
  -> save as models/face_recognition_sface_2021dec.onnx
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

import config
from utils import embedding_utils as emb
from utils.preprocessing import face_quality_ok
from utils import security


@dataclass
class RecognitionResult:
    employee_db_id: Optional[int]    # FK in employees table (None = unknown)
    employee_code: str               # e.g. EMP001 or "UNKNOWN"
    name: str
    similarity: float
    matched: bool


class FaceRecognizer:
    """Extracts SFace embeddings and identifies people against the gallery."""

    def __init__(self):
        if not config.SFACE_MODEL_PATH.exists():
            raise FileNotFoundError(
                "SFace model not found. Download it (see "
                "models/model_instructions.md) to: "
                f"{config.SFACE_MODEL_PATH}"
            )
        # official OpenCV wrapper: alignCrop + feature + cosine match
        self._model = cv2.FaceRecognizerSF.create(
            str(config.SFACE_MODEL_PATH), "")
        self._gallery: dict[int, dict] = {}   # db_id -> employee info
        self._gallery_matrix: Optional[np.ndarray] = None
        self._gallery_ids: list[int] = []
        self._gallery_row_to_emp: list[int] = []

    # ------------------------------------------------------------------
    # Embedding extraction
    # ------------------------------------------------------------------
    def get_embedding(self, frame: np.ndarray, face) -> Optional[np.ndarray]:
        """
        Align (alignCrop with 5 landmarks) then run the SFace CNN.
        `face` is a DetectedFace (its 15-elem detection row is used).
        Returns a L2-normalised 128-d vector, or None if quality gates
        reject the crop.
        """
        row = getattr(face, "row", None)
        if row is None:
            return None
        aligned = self._model.alignCrop(frame, row)
        ok, reason = face_quality_ok(aligned)
        if not ok:
            return None
        features = self._model.feature(aligned)      # (1, 128) float32
        return emb.l2_normalise(features[0])

    # ------------------------------------------------------------------
    # Gallery management (enrolled templates, decrypted in memory only)
    # ------------------------------------------------------------------
    def reload_gallery(self) -> int:
        """
        Load every active employee's embeddings from the database.
        Multiple shots per employee are stored as ONE averaged template
        plus the individual shots, so N cameras of the same person do not
        multiply false matches. Returns number of employees loaded.
        """
        from database.db_connection import Database

        rows = Database.query(
            "SELECT fe.id AS fid, fe.embedding_enc, e.id AS emp_id, "
            "e.employee_id, e.name "
            "FROM face_embeddings fe JOIN employees e ON fe.employee_fk = e.id "
            "WHERE e.is_active = 1"
        )
        templates: dict[int, list[np.ndarray]] = {}
        info: dict[int, dict] = {}
        for r in rows:
            try:
                vec = security.decrypt_embedding(r["embedding_enc"])
            except Exception:
                continue  # skip undecryptable rows (wrong key etc.)
            if len(vec) != config.EMBEDDING_SIZE:
                continue
            templates.setdefault(r["emp_id"], []).append(vec)
            info[r["emp_id"]] = {
                "employee_code": r["employee_id"],
                "name": r["name"],
            }

        rows_list: list[np.ndarray] = []
        ids: list[int] = []
        for emp_id, vecs in templates.items():
            if len(vecs) >= 3:
                # averaged template is robust; also keep individuals
                use = vecs + [emb.average_template(vecs)]
            else:
                use = vecs
            for v in use:
                rows_list.append(emb.l2_normalise(v))
                ids.append(emp_id)

        self._gallery = info
        self._gallery_row_to_emp = ids
        self._gallery_matrix = (
            np.vstack(rows_list) if rows_list else np.empty((0, 128), np.float32)
        )
        self._gallery_ids = list(set(ids))
        return len(self._gallery_ids)

    @property
    def gallery_size(self) -> int:
        return len(self._gallery_ids)

    # ------------------------------------------------------------------
    # Identification
    # ------------------------------------------------------------------
    def identify(self, embedding: np.ndarray,
                 threshold: float = None) -> RecognitionResult:
        """
        Nearest-neighbour identification against the gallery.
        Threshold defaults to the OpenCV Zoo verified SFace value.
        """
        thr = config.RECOGNITION_THRESHOLD if threshold is None else threshold
        if self._gallery_matrix is None or len(self._gallery_matrix) == 0:
            return RecognitionResult(None, "UNKNOWN", "Unknown Person", 0.0, False)

        sims = emb.similarity_matrix(embedding, self._gallery_matrix)
        idx = int(np.argmax(sims))
        score = float(sims[idx])
        if score < thr:
            return RecognitionResult(None, "UNKNOWN", "Unknown Person", score, False)

        emp_id = self._gallery_row_to_emp[idx]
        info = self._gallery.get(emp_id, {})
        return RecognitionResult(
            emp_id,
            info.get("employee_code", "UNKNOWN"),
            info.get("name", "Unknown"),
            score,
            True,
        )

    def similarity_against_gallery(self, embedding: np.ndarray) -> float:
        """Highest similarity this probe achieves vs any enrolled person."""
        res = self.identify(embedding, threshold=1.1)  # bypass threshold
        return res.similarity


_recognizer: Optional[FaceRecognizer] = None


def get_recognizer() -> FaceRecognizer:
    global _recognizer
    if _recognizer is None:
        _recognizer = FaceRecognizer()
    return _recognizer
