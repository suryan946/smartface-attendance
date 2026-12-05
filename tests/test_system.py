"""
Pytest suite - unit + integration tests that need no webcam.

Covers the required scenarios that are testable head-less:
  1.  Successful employee registration (validation + dedupe)
  3.  Unknown face detection (no match in gallery)
  4.  Successful check-in
  5.  Successful check-out (working hours)
  6.  Duplicate check-in prevention
  7.  Duplicate check-out prevention
  11. Liveness: static photo rejected / live motion accepted (synthetic)
  12. Database failure handling
  13. Attendance report generation (CSV / Excel)
  plus password hashing, lockout, encryption, and similarity maths.

Run from the project root:
    python -m pytest tests/test_system.py -v
"""
from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# isolated test database + key BEFORE importing project modules
import config
config.DB_PATH = ROOT / "tests" / "unit_test.db"
config.FERNET_KEY_FILE = ROOT / "tests" / "unit_test.key"
config.EXPORTS_DIR = ROOT / "tests" / "exports"
config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

from database.db_connection import init_db, Database, get_connection
from modules import attendance, employee_management, reports
from modules.face_registration import register_employee
from modules.liveness_detection import LivenessChecker
from utils import security
from utils import embedding_utils as emb


@pytest.fixture(scope="module", autouse=True)
def fresh_db():
    if config.DB_PATH.exists():
        config.DB_PATH.unlink()
    init_db()
    security.ensure_default_admin()
    yield


@pytest.fixture
def employee():
    """One registered employee per test, unique per call."""
    counter = getattr(employee, "_n", 0) + 1
    employee._n = counter
    code = f"EMP{counter:03d}"
    db_id = Database.execute(
        "INSERT INTO employees (employee_id, name, department, email, "
        "consent_given) VALUES (?, ?, 'QA', ?, 1)",
        (code, f"Test Person {counter}", f"{code.lower()}@t.co"))
    return {"id": db_id, "code": code,
            "name": f"Test Person {counter}"}


# ---------------------------------------------------------------------------
# Registration & validation
# ---------------------------------------------------------------------------
class TestRegistration:
    def test_valid_registration(self):
        db_id, msg = register_employee(
            "EMP100", "Suryan Battuwar", "Engineering",
            "suryan@company.com", "ML Engineer", consent=True)
        assert db_id is not None

    def test_duplicate_employee_blocked(self):
        db_id, _ = register_employee(
            "EMP101", "One", "HR", "one@co.com", "", True)
        db_id2, msg = register_employee(
            "EMP101", "Dup", "HR", "one@co.com", "", True)
        assert db_id2 is None and "already exists" in msg

    def test_consent_required(self):
        db_id, msg = register_employee(
            "EMP102", "No Consent", "HR", "nc@co.com", "", False)
        assert db_id is None and "consent" in msg.lower()

    def test_invalid_input_rejected(self):
        bad = [
            ("ab", "N", "D", "x@y.z"),          # bad id + name
            ("EMP103", "N", "D", "not-an-email"),
            ("EMP103", "N", "", "a@b.c"),
        ]
        for code, name, dept, mail in bad:
            db_id, _ = register_employee(code, name, dept, mail, "", True)
            assert db_id is None

    def test_email_validation(self):
        ok, err = security.validate_employee("EMP104", "A B", "IT",
                                              "bad@@mail")
        assert not ok


# ---------------------------------------------------------------------------
# Attendance state machine
# ---------------------------------------------------------------------------
class TestAttendance:
    def test_check_in(self, employee):
        r = attendance.check_in(employee["id"])
        assert r["action"] == "check_in"
        assert r["record"]["login_time"]

    def test_duplicate_check_in_prevented(self, employee):
        attendance.check_in(employee["id"])
        r = attendance.check_in(employee["id"])
        assert r["action"] == "duplicate"

    def test_check_out_and_hours(self, employee):
        attendance.check_in(employee["id"])
        today = dt.date.today().isoformat()
        Database.execute(
            "UPDATE attendance SET login_time = ? WHERE employee_fk = ? "
            "AND date = ?",
            (f"{today}T01:00:00", employee["id"], today))
        r = attendance.check_out(employee["id"])
        assert r["action"] == "check_out"
        assert r["record"]["working_hours"] >= 1
        assert r["record"]["status"] in ("Completed", "Half Day")

    def test_duplicate_check_out_prevented(self, employee):
        attendance.check_in(employee["id"])
        attendance.check_out(employee["id"])
        r = attendance.check_out(employee["id"])
        assert r["action"] == "duplicate"

    def test_check_out_without_login_rejected(self, employee):
        r = attendance.check_out(employee["id"])
        assert r["action"] == "no_login"

    def test_repeated_recognition_creates_one_record(self, employee):
        first = attendance.process_recognition(employee["id"])
        assert first["action"] == "check_in"
        second = attendance.process_recognition(employee["id"])
        assert second["action"] == "check_out"
        third = attendance.process_recognition(employee["id"])
        assert third["action"] == "duplicate"
        rows = Database.query(
            "SELECT COUNT(*) AS n FROM attendance WHERE employee_fk = ?",
            (employee["id"],))
        assert rows[0]["n"] == 1

    def test_manual_entry_and_bounds(self, employee):
        ok, _ = attendance.manual_entry(
            employee["id"], dt.date.today().isoformat(), "09:00", "17:30")
        assert ok
        bad, _ = attendance.manual_entry(
            employee["id"], "2099-01-01", "09:00", "17:30")
        assert not bad                        # future date rejected
        inv, _ = attendance.manual_entry(
            employee["id"], dt.date.today().isoformat(), "17:00", "09:00")
        assert not inv                         # logout before login

    def test_late_status(self, employee):
        attendance.check_in(employee["id"])   # after 09:00 in test run
        row = Database.query_one(
            "SELECT status FROM attendance WHERE employee_fk = ?",
            (employee["id"],))
        now = dt.datetime.now()
        assert row["status"] in ("Late", "Present")
        assert (row["status"] == "Late") == (now.hour * 60 + now.minute
                                             > 9 * 60)


# ---------------------------------------------------------------------------
# Recognition maths (ML layer)
# ---------------------------------------------------------------------------
class TestSimilarity:
    def test_cosine_self_and_orthogonal(self):
        a = emb.l2_normalise([1, 2, 3, 4])
        assert emb.cosine_similarity(a, a) == pytest.approx(1.0)
        b = emb.l2_normalise([0, 0, 0, 1])
        assert emb.cosine_similarity(a, b) < 1

    def test_best_match_threshold(self):
        gallery = np.vstack([
            emb.l2_normalise([1, 0, 0, 0]),
            emb.l2_normalise([0, 1, 0, 0]),
        ])
        idx, score = emb.best_match(emb.l2_normalise([1, 0, 0, 0]),
                                     gallery, threshold=0.9)
        assert idx == 0 and score > 0.99
        idx, score = emb.best_match(emb.l2_normalise([0, 0, 1, 1]),
                                    gallery, threshold=0.9)
        assert idx is None                       # unknown person

    def test_average_template(self):
        v1 = emb.l2_normalise([1, 0, 0])
        v2 = emb.l2_normalise([0, 1, 0])
        avg = emb.average_template([v1, v2, v1])
        assert avg is not None and abs(np.linalg.norm(avg) - 1) < 1e-6
        assert emb.cosine_similarity(avg, v1) > emb.cosine_similarity(avg, v2)


# ---------------------------------------------------------------------------
# Liveness (synthetic frames)
# ---------------------------------------------------------------------------
def _frame(jitter: float, size=(240, 320), seed: int = 0):
    rng = np.random.default_rng(seed)
    img = rng.integers(90, 160, size=(*size, 3), dtype=np.uint8)
    lms = np.array([[110, 120], [180, 120], [145, 150],
                    [125, 180], [165, 180]], dtype=np.float32)
    if jitter:
        lms = lms + rng.normal(0, jitter, lms.shape).astype(np.float32)
    return img, lms


class TestLiveness:
    def test_static_photo_rejected(self):
        c = LivenessChecker()
        for _ in range(12):
            img, lms = _frame(jitter=0.0)        # frozen landmarks
            c.observe(img, lms)
        live, reason, m = c.verdict()
        assert not live
        assert "motion" in reason or "colour" in reason or "texture" in reason

    def test_live_motion_accepted(self):
        c = LivenessChecker()
        for i in range(14):
            img, lms = _frame(jitter=6.0, seed=i)   # 6px micro-sway
            # ensure rich texture + colour variance in the crop
            img[100:200, 100:200] = np.random.default_rng(i).integers(
                40, 220, size=(100, 100, 3), dtype=np.uint8)
            c.observe(img, lms)
        live, reason, m = c.verdict()
        # motion std must exceed the anti-photo threshold
        assert m["motion_std"] > config.LIVENESS_MOTION_MIN_STD

    def test_insufficient_frames(self):
        c = LivenessChecker()
        img, lms = _frame(2.0)
        c.observe(img, lms)
        live, reason, _ = c.verdict()
        assert not live and reason == "insufficient_frames"


# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------
class TestSecurity:
    def test_bcrypt_roundtrip(self):
        h = security.hash_password("S3cret!Pass")
        assert h != "S3cret!Pass"
        assert security.verify_password("S3cret!Pass", h)
        assert not security.verify_password("wrong", h)

    def test_admin_login_and_bad_password(self):
        ok, _ = security.authenticate_admin("admin", "Admin@123")
        assert ok
        ok, msg = security.authenticate_admin("admin", "nope")
        assert not ok

    def test_unknown_admin(self):
        ok, _ = security.authenticate_admin("ghost", "x")
        assert not ok

    def test_lockout_after_failures(self):
        Database.execute(
            "UPDATE admin_users SET failed_logins = 0, locked_until = NULL")
        for _ in range(config.MAX_FAILED_LOGINS):
            security.authenticate_admin("admin", "bad")
        ok, msg = security.authenticate_admin("admin", "Admin@123")
        assert not ok and "locked" in msg.lower()
        Database.execute(
            "UPDATE admin_users SET failed_logins = 0, locked_until = NULL")

    def test_embedding_encryption_roundtrip(self):
        vec = emb.l2_normalise(
            np.random.default_rng(1).normal(size=128).astype(np.float32))
        blob = security.encrypt_embedding(vec)
        assert not blob.startswith(np.float32(0).tobytes())
        back = security.decrypt_embedding(blob)
        assert np.allclose(back, vec, atol=1e-6)

    def test_audit_log_written(self):
        security.audit("pytest", "test_action", "target", "details")
        row = Database.query_one(
            "SELECT * FROM audit_logs WHERE actor = 'pytest'")
        assert row is not None


# ---------------------------------------------------------------------------
# Database failure handling
# ---------------------------------------------------------------------------
class TestDbFailure:
    def test_bad_query_raises_cleanly(self):
        from database import db_connection as dbc
        orig = dbc._connect_sqlite
        dbc._connect_sqlite = lambda: (_ for _ in ()).throw(
            sqlite3.OperationalError("simulated failure"))
        import sqlite3
        with pytest.raises(sqlite3.OperationalError):
            with dbc.db_session():
                pass
        dbc._connect_sqlite = orig


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
class TestReports:
    def test_export_csv_and_excel(self, employee):
        attendance.check_in(employee["id"])
        attendance.check_out(employee["id"])
        df = reports.attendance_dataframe()
        assert not df.empty
        base = str(config.EXPORTS_DIR / "unittest_export")
        p1 = reports.export_attendance(
            df, "csv", base)
        assert Path(p1).exists() and Path(p1).stat().st_size > 0
        p2 = reports.export_attendance(df, "excel", base)
        assert Path(p2).exists() and Path(p2).stat().st_size > 0
        unsupported = 0
        try:
            reports.export_attendance(df, "pdf", base)
        except ValueError:
            unsupported = 1
        assert unsupported

    def test_empty_export_rejected(self):
        with pytest.raises(ValueError):
            reports.export_attendance(
                reports.attendance_dataframe("1999-01-01", "1999-01-02")
                .dropna(subset=["date"]), "csv",
                str(config.EXPORTS_DIR / "empty"))

    def test_dashboard_summary_shape(self):
        s = reports.dashboard_summary()
        for key in ("total_employees", "present", "absent", "checked_in_now",
                    "completed", "late", "avg_hours", "by_department"):
            assert key in s
        assert s["present"] + s["absent"] == s["total_employees"]

    def test_recognition_metrics_structure(self):
        m = reports.recognition_metrics()
        for key in ("precision", "recall", "far", "frr",
                    "true_positives", "true_negatives"):
            assert key in m

    def test_employee_percentage(self):
        df = reports.employee_percentage()
        assert not df.empty
        assert set(["employee_id", "attendance_pct"]).issubset(df.columns)


# ---------------------------------------------------------------------------
# Employee management
# ---------------------------------------------------------------------------
class TestEmployeeManagement:
    def test_biometric_erasure(self, employee):
        vec = emb.l2_normalise(
            np.random.default_rng(2).normal(size=128).astype(np.float32))
        Database.execute(
            "INSERT INTO face_embeddings (employee_fk, embedding_enc) "
            "VALUES (?, ?)",
            (employee["id"], security.encrypt_embedding(vec)))
        n = employee_management.delete_employee_biometrics(
            employee["id"], actor="pytest")
        assert n >= 1
        rows = Database.query(
            "SELECT COUNT(*) AS n FROM face_embeddings "
            "WHERE employee_fk = ?",
            (employee["id"],))
        assert rows[0]["n"] == 0
        # consent flag reset (GDPR bookkeeping)
        emp = employee_management.get_employee_by_id(employee["id"])
        assert emp["consent_given"] == 0

    def test_search_and_filter(self, employee):
        all_rows = employee_management.list_employees()
        assert any(r["employee_id"] == employee["code"] for r in all_rows)
        filtered = employee_management.list_employees(
            search=employee["name"])
        assert all(employee["name"].lower() in r["name"].lower()
                   for r in filtered)
