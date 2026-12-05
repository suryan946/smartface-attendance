"""
Employee face registration module.

Workflow:
  1. Validate + consent check (no biometric capture without explicit consent).
  2. Duplicate guard - the new face must NOT match an already enrolled
     person above DUPLICATE_REGISTRATION_THRESHOLD.
  3. Capture REGISTRATION_NUM_IMAGES aligned faces from the webcam
     (spaced out in time so pose/expression/lighting vary).
  4. Extract a 128-d SFace embedding for each shot, average them into a
     robust template, encrypt EVERYTHING with Fernet, store in
     face_embeddings.

The capture loop yields frames so the Streamlit UI can show a live
preview with a progress bar and quality feedback.
"""
from __future__ import annotations

import time
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

import config
from database.db_connection import Database
from modules.face_detection import get_detector
from modules.face_recognition import get_recognizer
from utils import embedding_utils as emb
from utils import security
from utils import security as sec


def register_employee(employee_id: str, name: str, department: str,
                      email: str, role: str, consent: bool
                      ) -> tuple[Optional[int], str]:
    """
    Create the employee row (no faces yet). Returns (db_id, message).
    Consent is mandatory for biometric enrolment.
    """
    ok, err = sec.validate_employee(employee_id, name, department, email)
    if not ok:
        return None, err
    if not consent:
        return None, ("Explicit consent is required before biometric "
                      "enrolment (privacy policy).")
    dup = Database.query_one(
        "SELECT id FROM employees WHERE employee_id = ? OR email = ?",
        (employee_id, email),
    )
    if dup:
        return None, "An employee with this ID or email already exists."
    db_id = Database.execute(
        "INSERT INTO employees (employee_id, name, department, email, role, "
        "consent_given) VALUES (?, ?, ?, ?, ?, 1)",
        (employee_id, name.strip(), department.strip(),
         email.strip().lower(), (role or "").strip() or None),
    )
    sec.audit("system", "register_employee", employee_id,
              f"{name} / {department}")
    return db_id, f"Employee {name} ({employee_id}) created. Capture faces next."


def check_duplicate_face(embedding: np.ndarray) -> tuple[bool, str]:
    """
    Compare a candidate embedding against the whole gallery.
    Returns (is_duplicate, existing employee code).
    """
    rec = get_recognizer()
    res = rec.identify(
        embedding, threshold=config.DUPLICATE_REGISTRATION_THRESHOLD
    )
    if res.matched:
        emp = Database.query_one(
            "SELECT employee_id, name FROM employees WHERE id = ?",
            (res.employee_db_id,),
        )
        who = f"{emp['name']} ({emp['employee_id']})" if emp else "someone"
        return True, f"Face already registered as {who}."
    return False, ""


def store_embeddings(employee_db_id: int,
                     embeddings: list[np.ndarray]) -> int:
    """Encrypt and persist the enrolment vectors. Returns rows written."""
    for e in embeddings:
        enc = sec.encrypt_embedding(emb.l2_normalise(e))
        Database.execute(
            "INSERT INTO face_embeddings (employee_fk, embedding_enc) "
            "VALUES (?, ?)",
            (employee_db_id, enc),
        )
    # averaged template (class centroid) is stored too
    template = emb.average_template(embeddings)
    if template is not None:
        Database.execute(
            "INSERT INTO face_embeddings (employee_fk, embedding_enc) "
            "VALUES (?, ?)",
            (employee_db_id, sec.encrypt_embedding(template)),
        )
    get_recognizer().reload_gallery()
    return len(embeddings) + 1


def capture_faces_from_camera(progress_cb: Optional[Callable[[int, int, str], None]] = None,
                              capture_target: Optional[int] = None,
                              frame_source: Optional[Iterator[np.ndarray]] = None
                              ) -> tuple[bool, list[np.ndarray], str]:
    """
    Capture high-quality aligned faces from the webcam.

    The Streamlit UI passes `frame_source` - a generator of BGR frames -
    so the web layer stays in control of the OpenCV VideoCapture loop.

    Returns (success, list_of_embeddings, message).
    """
    target = capture_target or config.REGISTRATION_NUM_IMAGES
    detector = get_detector()
    recognizer = get_recognizer()
    embeddings: list[np.ndarray] = []
    last_capture = 0.0

    frames = frame_source
    if frames is None:  # standalone use (python -m modules.face_registration)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return False, [], "Cannot open the webcam."

        def frames():  # generator closes over cap
            while True:
                ok, f = cap.read()
                if not ok:
                    cap.release()
                    return
                yield f

    for frame in frames:
        faces = detector.detect(frame)
        if progress_cb:
            progress_cb(len(embeddings), target,
                       f"{len(faces)} face(s) in view")
        if len(faces) != 1:
            if progress_cb:
                note = "No face detected" if not faces else \
                    "Multiple faces - only ONE person allowed"
                progress_cb(len(embeddings), target, note)
            continue

        f = faces[0]
        x, y, w, h = f.bbox
        if w < config.MIN_FACE_SIZE_PX:
            if progress_cb:
                progress_cb(len(embeddings), target, "Move closer to the camera")
            continue

        embedding = recognizer.get_embedding(frame, f)
        if embedding is None:
            if progress_cb:
                progress_cb(len(embeddings), target,
                            "Poor quality (blur/dark) - improve lighting")
            continue

        now = time.time()
        if now - last_capture < config.REGISTRATION_CAPTURE_INTERVAL:
            continue

        is_dup, who = check_duplicate_face(embedding)
        if is_dup:
            return False, [], f"Registration blocked: {who}"

        embeddings.append(embedding)
        last_capture = now
        if progress_cb:
            progress_cb(len(embeddings), target,
                        f"Captured {len(embeddings)}/{target}")
        if len(embeddings) >= target:
            return True, embeddings, f"Captured {target} face images."

    return (True if len(embeddings) >= 8 else False, embeddings,
            f"Capture finished with {len(embeddings)} usable images "
            f"(minimum 8).")
