"""
Attendance module - the check-in / check-out state machine.

State machine (per employee, per day):

    (no row)  --recognized-->  login_time set, status = Present|Late
    (login)   --recognized-->  logout_time set, working_hours computed,
                              status = Completed|Half Day
    (login+logout) --recognized--> ignored (duplicate prevention)

All transitions are guarded by the UNIQUE(employee_fk, date) constraint
and by explicit checks, so repeated recognitions never create duplicate
records or overwrite existing timestamps.
"""
from __future__ import annotations

import datetime as dt
from typing import Optional

import config
from database.db_connection import Database
from modules.employee_management import get_employee_by_id


def _today() -> str:
    return dt.date.today().isoformat()


def _now() -> dt.datetime:
    return dt.datetime.now()


def _parse_time(hhmm: str, day: dt.date) -> dt.datetime:
    h, m = (int(x) for x in hhmm.split(":"))
    return dt.datetime.combine(day, dt.time(h, m))


# ---------------------------------------------------------------------------
# Core state machine
# ---------------------------------------------------------------------------
def check_in(employee_db_id: int) -> dict:
    """
    Record a login. Returns an action report:
        {"action": "check_in"|"duplicate", "record": {...}}
    """
    today = _today()
    row = Database.query_one(
        "SELECT * FROM attendance WHERE employee_fk = ? AND date = ?",
        (employee_db_id, today),
    )
    if row is not None and row["login_time"]:
        return {"action": "duplicate", "record": row,
                "message": "Already checked in today."}

    now = _now()
    cutoff = _parse_time(config.WORK_START_TIME, now.date())
    status = "Late" if now > cutoff else "Present"

    if row is None:
        rid = Database.execute(
            "INSERT INTO attendance (employee_fk, date, login_time, status) "
            "VALUES (?, ?, ?, ?)",
            (employee_db_id, today, now.isoformat(timespec="seconds"), status),
        )
        row = Database.query_one("SELECT * FROM attendance WHERE id = ?", (rid,))
    else:  # row exists (e.g. Absent placeholder) without a login
        Database.execute(
            "UPDATE attendance SET login_time = ?, status = ?, marked_by='system' "
            "WHERE id = ?",
            (now.isoformat(timespec="seconds"), status, row["id"]),
        )
        row = Database.query_one("SELECT * FROM attendance WHERE id = ?",
                                 (row["id"],))
    return {"action": "check_in", "record": row, "message": f"Check-in at {now:%I:%M %p} ({status})."}


def check_out(employee_db_id: int) -> dict:
    """Record a logout; computes working hours; guards duplicates."""
    today = _today()
    row = Database.query_one(
        "SELECT * FROM attendance WHERE employee_fk = ? AND date = ?",
        (employee_db_id, today),
    )
    if row is None or not row["login_time"]:
        return {"action": "no_login",
                "message": "No check-in found for today - cannot check out."}
    if row["logout_time"]:
        return {"action": "duplicate", "record": row,
                "message": "Already checked out today."}

    now = _now()
    login = dt.datetime.fromisoformat(str(row["login_time"]))
    hours = max(0.0, round((now - login).total_seconds() / 3600.0, 2))
    status = "Completed" if hours >= config.MIN_WORKING_HOURS else "Half Day"

    Database.execute(
        "UPDATE attendance SET logout_time = ?, working_hours = ?, status = ? "
        "WHERE id = ?",
        (now.isoformat(timespec="seconds"), hours, status, row["id"]),
    )
    row = Database.query_one("SELECT * FROM attendance WHERE id = ?", (row["id"],))
    return {"action": "check_out", "record": row,
            "message": f"Check-out at {now:%I:%M %p}. Worked {hours:g} h ({status})."}


def process_recognition(employee_db_id: int) -> dict:
    """
    Decide what a recognition event means: first sighting of the day is a
    check-in, second is a check-out, anything after is a duplicate.
    """
    row = Database.query_one(
        "SELECT * FROM attendance WHERE employee_fk = ? AND date = ?",
        (employee_db_id, _today()),
    )
    if row is None or not row["login_time"]:
        return check_in(employee_db_id)
    if not row["logout_time"]:
        return check_out(employee_db_id)
    return {"action": "duplicate", "record": row,
            "message": "Attendance already completed for today."}


# ---------------------------------------------------------------------------
# Manual correction (admin override when recognition fails)
# ---------------------------------------------------------------------------
def manual_entry(employee_db_id: int, date: str, login: Optional[str],
                 logout: Optional[str], notes: str = "",
                 actor: str = "admin") -> tuple[bool, str]:
    """
    Insert/overwrite an attendance record by hand. Times are 'HH:MM'.
    Logged in the audit trail.
    """
    try:
        day = dt.date.fromisoformat(date)
    except ValueError:
        return False, "Date must be YYYY-MM-DD."
    if day > dt.date.today():
        return False, "Cannot mark a future date."

    def parse(t: Optional[str]) -> Optional[dt.datetime]:
        if not t:
            return None
        return _parse_time(t, day)

    try:
        li, lo = parse(login), parse(logout)
    except ValueError:
        return False, "Times must be HH:MM."
    if li and lo and lo < li:
        return False, "Logout time must be after login time."

    hours = None
    status = "Manual"
    if li and lo:
        hours = round((lo - li).total_seconds() / 3600.0, 2)
        status = "Completed" if hours >= config.MIN_WORKING_HOURS else "Half Day"
    elif li:
        cutoff = _parse_time(config.WORK_START_TIME, day)
        status = "Late" if li > cutoff else "Manual"

    Database.execute(
        "INSERT INTO attendance (employee_fk, date, login_time, logout_time, "
        "working_hours, status, marked_by, notes) VALUES (?, ?, ?, ?, ?, ?, "
        "'manual', ?) "
        "ON CONFLICT(employee_fk, date) DO UPDATE SET login_time=excluded.login_time, "
        "logout_time=excluded.logout_time, working_hours=excluded.working_hours, "
        "status=excluded.status, marked_by='manual', notes=excluded.notes",
        (employee_db_id, date,
         li.isoformat(timespec="seconds") if li else None,
         lo.isoformat(timespec="seconds") if lo else None,
         hours, status, notes),
    )
    from utils import security
    security.audit(actor, "manual_attendance", str(employee_db_id),
                   f"{date} {login or '-'} {logout or '-'}")
    return True, "Attendance record saved."


def get_status(employee_db_id: int) -> dict:
    """Today's state for one employee (drives the UI indicator)."""
    row = Database.query_one(
        "SELECT * FROM attendance WHERE employee_fk = ? AND date = ?",
        (employee_db_id, _today()),
    )
    if row is None:
        return {"state": "not_checked_in"}
    if row["login_time"] and not row["logout_time"]:
        return {"state": "checked_in", "record": row}
    if row["logout_time"]:
        return {"state": "completed", "record": row}
    return {"state": "not_checked_in", "record": row}
