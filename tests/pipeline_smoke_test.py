"""
End-to-end smoke test of the FULL pipeline on real face photos
(detector -> preprocessing -> CNN embedding -> gallery -> identification
-> attendance state machine), using a throwaway test database.

Run from the project root:
    python tests/pipeline_smoke_test.py
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# use an isolated test DB before anything imports config-dependent modules
import config
config.DB_PATH = ROOT / "tests" / "smoke_test.db"
config.FERNET_KEY_FILE = ROOT / "tests" / "smoke_test.key"

if config.DB_PATH.exists():
    config.DB_PATH.unlink()

from database.db_connection import init_db, Database, db_session
from modules.face_detection import get_detector
from modules.face_recognition import get_recognizer
from modules import attendance, employee_management
from modules.face_registration import store_embeddings
from utils import security

TESTS_DIR = ROOT / "tests"
IMAGES = [
    ("EMP001", "Albert Einstein", "wiki_Albert_Einstein_Head.jpg"),
    ("EMP002", "Marilyn Monroe", "wiki_Marilyn_Monroe_1952.jpg"),
    ("EMP003", "Mark Twain", "wiki_Mark_Twain_by_AF_Bradley.jpg"),
    ("EMP004", "Lena", "testimg_lena.jpg"),
]


def load(path: str) -> np.ndarray:
    img = cv2.imread(str(TESTS_DIR / path))
    assert img is not None, f"cannot read {path}"
    return img


def shrink(img: np.ndarray, max_dim: int = 900) -> np.ndarray:
    """Downscale very large photos so YuNet works at its sweet spot."""
    h, w = img.shape[:2]
    s = max_dim / max(h, w)
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)),
                         interpolation=cv2.INTER_AREA)
    return img


def embed_of(img: np.ndarray):
    img = shrink(img)
    faces = get_detector().detect(img)
    assert len(faces) >= 1, "detector found no face"
    f = max(faces, key=lambda d: d.bbox[2] * d.bbox[3])
    e = get_recognizer().get_embedding(img, f)
    assert e is not None, "embedding extraction failed"
    return e


def main() -> None:
    init_db()
    security.ensure_default_admin()
    files = {c: f for c, _, f in IMAGES}

    # --- enrol every employee ------------------------------------------
    ids = {}
    for code, name, file in IMAGES:
        Database.execute(
            "INSERT INTO employees (employee_id, name, department, email, "
            "consent_given) VALUES (?, ?, 'Test', ?, 1)",
            (code, name, f"{code.lower()}@test.com"))
        ids[code] = Database.query_one(
            "SELECT id FROM employees WHERE employee_id = ?", (code,))["id"]

        img = load(file)
        # several slightly-perturbed enrolment shots from the same photo
        embs = []
        for angle in (-8, 0, 8):
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h))
            embs.append(embed_of(rotated))
        store_embeddings(ids[code], embs)
        print(f"enrolled {code} ({name}) with {len(embs)} embeddings")

    gallery_n = get_recognizer().reload_gallery()
    print(f"gallery holds {gallery_n} employees")
    assert gallery_n == len(IMAGES)

    # --- genuine matches: same photo, un-rotated, must identify ---------
    print("\n-- genuine match tests --")
    for code, name, file in IMAGES:
        probe = embed_of(load(file))
        res = get_recognizer().identify(probe)
        print(f"{code}: matched={res.employee_code} sim={res.similarity:.3f}")
        assert res.matched and res.employee_code == code, \
            f"expected {code}, got {res.employee_code} (sim {res.similarity:.3f})"

    # --- impostor test: Einstein vs a gallery WITHOUT Einstein --------
    rec = get_recognizer()
    Database.execute("UPDATE employees SET is_active = 0 "
                     "WHERE employee_id = 'EMP001'")
    rec.reload_gallery()
    probe = embed_of(load(files["EMP001"]))
    res = rec.identify(probe)
    print(f"Einstein vs (Monroe, Twain, Lena): matched={res.employee_code} "
          f"sim={res.similarity:.3f} (must be UNKNOWN)")
    assert not res.matched, \
        "impostor wrongly identified (false accept!)"
    # cross-similarity sanity: Einstein vs others should be well below 0.363
    assert res.similarity < config.RECOGNITION_THRESHOLD
    Database.execute("UPDATE employees SET is_active = 1 "
                     "WHERE employee_id = 'EMP001'")
    rec.reload_gallery()

    # --- attendance state machine --------------------------------------
    print("\n-- attendance state machine --")
    r1 = attendance.check_in(ids["EMP001"])
    assert r1["action"] == "check_in"
    print("check_in OK:", r1["message"])

    r2 = attendance.check_in(ids["EMP001"])
    assert r2["action"] == "duplicate", "duplicate check-in not prevented"
    print("duplicate check-in blocked OK")

    # simulate a full 9-hour workday, then check out
    today = dt.date.today().isoformat()
    with db_session() as conn:
        conn.execute(
            "UPDATE attendance SET login_time = ? WHERE employee_fk = ? "
            "AND date = ?",
            (f"{today}T01:00:00", ids["EMP001"], today))
    r3 = attendance.check_out(ids["EMP001"])
    assert r3["action"] == "check_out"
    print("check_out OK:", r3["message"])
    assert r3["record"]["working_hours"] > config.MIN_WORKING_HOURS
    assert r3["record"]["status"] == "Completed"

    r4 = attendance.check_out(ids["EMP001"])
    assert r4["action"] == "duplicate", "duplicate check-out not prevented"
    print("duplicate check-out blocked OK")

    r5 = attendance.process_recognition(ids["EMP001"])
    assert r5["action"] == "duplicate"
    print("post-completion recognition ignored OK")

    # --- unknown face (random noise never detects; use a real but
    #     unregistered face: Einstein with EMP001 removed from gallery) --
    Database.execute("UPDATE employees SET is_active = 0")
    rec.reload_gallery()
    probe = embed_of(load(files["EMP001"]))
    res = rec.identify(probe)
    print(f"empty gallery identify: matched={res.matched} "
          f"sim={res.similarity:.3f}")
    assert not res.matched
    Database.execute("UPDATE employees SET is_active = 1")
    rec.reload_gallery()

    # --- security: embeddings are encrypted at rest ---------------------
    row = Database.query_one(
        "SELECT embedding_enc FROM face_embeddings LIMIT 1")
    raw = bytes(row["embedding_enc"])
    assert not raw.startswith(b"\x00"), "embedding looks like raw float data"
    vec = security.decrypt_embedding(raw)
    assert len(vec) == config.EMBEDDING_SIZE and abs(np.linalg.norm(vec) - 1) < 1e-3
    print(f"embedding encryption roundtrip OK (norm={np.linalg.norm(vec):.4f})")

    # --- admin auth ------------------------------------------------------
    ok, msg = security.authenticate_admin("admin", "Admin@123")
    assert ok, msg
    bad, _ = security.authenticate_admin("admin", "wrong")
    assert not bad
    print("admin auth OK")

    # --- duplicate registration guard ------------------------------------
    from modules.face_registration import check_duplicate_face
    is_dup, who = check_duplicate_face(embed_of(load(files["EMP001"])))
    print(f"duplicate guard: dup={is_dup} ({who})")
    assert is_dup

    print("\nALL SMOKE TESTS PASSED [OK]")


if __name__ == "__main__":
    main()
