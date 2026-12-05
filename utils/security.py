"""
Security utilities:
  - bcrypt password hashing for admin accounts
  - Fernet (AES-128-CBC + HMAC-SHA256) encryption for face embeddings at rest
  - audit logging
  - input validation helpers

Biometric templates are treated as secrets: they are encrypted before they
ever touch the database, and the key never leaves the local `keys/` folder.
"""
from __future__ import annotations

import datetime as dt
import ipaddress
import re
from pathlib import Path
from typing import Optional

import bcrypt
from cryptography.fernet import Fernet, InvalidToken

import config
from database.db_connection import Database

_fernet: Optional[Fernet] = None


# ---------------------------------------------------------------------------
# Fernet key management (embedding encryption)
# ---------------------------------------------------------------------------
def _load_fernet() -> Fernet:
    """Load (or create on first run) the Fernet key."""
    global _fernet
    if _fernet is not None:
        return _fernet
    key_file: Path = config.FERNET_KEY_FILE
    if not key_file.exists():
        key_file.write_bytes(Fernet.generate_key())
        # restrictive on POSIX; on Windows the user profile ACL applies
        try:
            key_file.chmod(0o600)
        except OSError:
            pass
    _fernet = Fernet(key_file.read_bytes())
    return _fernet


def encrypt_bytes(data: bytes) -> bytes:
    """Encrypt a binary payload (e.g. a pickled embedding vector)."""
    return _load_fernet().encrypt(data)


def decrypt_bytes(token: bytes) -> bytes:
    """Decrypt a payload produced by encrypt_bytes. Raises InvalidToken."""
    try:
        return _load_fernet().decrypt(token)
    except InvalidToken:
        raise


def encrypt_embedding(embedding) -> bytes:
    """Encrypt a NumPy float32 embedding vector for storage."""
    import numpy as np
    return encrypt_bytes(embedding.astype(np.float32).tobytes())


def decrypt_embedding(blob: bytes):
    """Decrypt a stored embedding back into a float32 NumPy array."""
    import numpy as np
    return np.frombuffer(decrypt_bytes(bytes(blob)), dtype=np.float32).copy()


# ---------------------------------------------------------------------------
# Password hashing (bcrypt)
# ---------------------------------------------------------------------------
def hash_password(plain: str) -> str:
    """Return a bcrypt hash (salt embedded, config-defined cost)."""
    return bcrypt.hashpw(
        plain.encode("utf-8"), bcrypt.gensalt(rounds=config.BCRYPT_ROUNDS)
    ).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Admin authentication with lockout
# ---------------------------------------------------------------------------
def authenticate_admin(username: str, password: str) -> tuple[bool, str]:
    """
    Verify admin credentials. Enforces a failed-login lockout.

    Returns (success, message).
    """
    if not username or not password:
        return False, "Username and password are required."

    row = Database.query_one(
        "SELECT * FROM admin_users WHERE username = ?", (username.strip(),)
    )
    if row is None:
        audit("anonymous", "login_failed", username, "unknown user")
        return False, "Invalid username or password."

    if row["locked_until"]:
        until = dt.datetime.fromisoformat(str(row["locked_until"]))
        if dt.datetime.now() < until:
            audit(username, "login_locked", username, "account locked")
            return False, "Account locked. Try again later."

    if verify_password(password, row["password_hash"]):
        Database.execute(
            "UPDATE admin_users SET failed_logins = 0, locked_until = NULL "
            "WHERE id = ?",
            (row["id"],),
        )
        audit(username, "login_success", username, "admin logged in")
        return True, f"Welcome, {row['full_name'] or row['username']}!"

    failed = row["failed_logins"] + 1
    locked_until = None
    if failed >= config.MAX_FAILED_LOGINS:
        locked_until = (
            dt.datetime.now() + dt.timedelta(minutes=config.LOCKOUT_MINUTES)
        ).isoformat(timespec="seconds")
    Database.execute(
        "UPDATE admin_users SET failed_logins = ?, locked_until = ? WHERE id = ?",
        (failed, locked_until, row["id"]),
    )
    audit(username, "login_failed", username, f"bad password (#{failed})")
    return False, "Invalid username or password."


def ensure_default_admin() -> None:
    """Create the default admin account on first run (idempotent)."""
    row = Database.query_one(
        "SELECT id FROM admin_users WHERE username = ?",
        (config.DEFAULT_ADMIN_USER,),
    )
    if row is None:
        Database.execute(
            "INSERT INTO admin_users (username, password_hash, role, full_name) "
            "VALUES (?, ?, 'admin', 'System Administrator')",
            (config.DEFAULT_ADMIN_USER,
             hash_password(config.DEFAULT_ADMIN_PASSWORD)),
        )
        audit("system", "create_admin", config.DEFAULT_ADMIN_USER,
              "default admin created")


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------
def audit(actor: str, action: str, target: str = "", details: str = "") -> None:
    """Append an entry to the immutable audit trail."""
    try:
        Database.execute(
            "INSERT INTO audit_logs (actor, action, target, details, ip_address)"
            " VALUES (?, ?, ?, ?, ?)",
            (actor, action, target, details, "local"),
        )
    except Exception:  # never let auditing break the main flow
        pass


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
_EMPID_RE = re.compile(r"^[A-Za-z0-9]{3,20}$")


def validate_employee(employee_id: str, name: str, department: str,
                      email: str) -> tuple[bool, str]:
    """Validate registration form input; returns (ok, error message)."""
    if not _EMPID_RE.match(employee_id or ""):
        return False, "Employee ID must be 3-20 letters/digits (e.g. EMP001)."
    if not name or len(name.strip()) < 2 or len(name) > 100:
        return False, "Name must be 2-100 characters."
    if not department or len(department) > 50:
        return False, "Department is required (max 50 chars)."
    if not email or not _EMAIL_RE.match(email):
        return False, "A valid email address is required."
    return True, ""


def validate_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False
