"""
Employee management (CRUD) + biometric-data deletion (right to erasure).
"""
from __future__ import annotations

import datetime as dt
from typing import Optional

from database.db_connection import Database
from utils import security as sec


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------
def get_employee_by_id(db_id: int) -> Optional[dict]:
    return Database.query_one("SELECT * FROM employees WHERE id = ?", (db_id,))


def get_employee_by_code(code: str) -> Optional[dict]:
    return Database.query_one(
        "SELECT * FROM employees WHERE employee_id = ?", (code,)
    )


def list_employees(search: str = "", department: str = "",
                   active_only: bool = False) -> list[dict]:
    """Searchable, filterable employee listing with attendance summary."""
    sql = (
        "SELECT e.id, e.employee_id, e.name, e.department, e.email, e.role, "
        "e.is_active, e.consent_given, e.created_at, "
        "COUNT(fe.id) AS face_count, "
        "SUM(CASE WHEN a.date = ? THEN 1 ELSE 0 END) AS present_today "
        "FROM employees e "
        "LEFT JOIN face_embeddings fe ON fe.employee_fk = e.id "
        "LEFT JOIN attendance a ON a.employee_fk = e.id "
        "WHERE 1=1 "
    )
    params: list = [dt.date.today().isoformat()]
    if search:
        sql += "AND (e.name LIKE ? OR e.employee_id LIKE ? OR e.email LIKE ?) "
        like = f"%{search}%"
        params += [like, like, like]
    if department and department != "All":
        sql += "AND e.department = ? "
        params.append(department)
    if active_only:
        sql += "AND e.is_active = 1 "
    sql += ("GROUP BY e.id ORDER BY e.employee_id")
    return Database.query(sql, params)


def departments() -> list[str]:
    rows = Database.query(
        "SELECT DISTINCT department FROM employees WHERE is_active = 1 "
        "ORDER BY department"
    )
    return [r["department"] for r in rows]


# ---------------------------------------------------------------------------
# Mutations
# ---------------------------------------------------------------------------
def update_employee(db_id: int, name: str, department: str, email: str,
                    role: str, actor: str = "admin") -> None:
    ok, err = sec.validate_employee("EMPX999", name, department, email)
    if not ok and "Employee ID" not in err:
        raise ValueError(err)
    Database.execute(
        "UPDATE employees SET name = ?, department = ?, email = ?, role = ? "
        "WHERE id = ?",
        (name.strip(), department.strip(), email.strip().lower(),
         (role or "").strip() or None, db_id),
    )
    sec.audit(actor, "update_employee", str(db_id), name)


def set_active(db_id: int, active: bool, actor: str = "admin") -> None:
    Database.execute(
        "UPDATE employees SET is_active = ? WHERE id = ?",
        (1 if active else 0, db_id),
    )
    sec.audit(actor, ("activate" if active else "deactivate") + "_employee",
              str(db_id), "")


def delete_employee_biometrics(db_id: int, actor: str = "admin") -> int:
    """
    GDPR-style biometric erasure: remove every face embedding for this
    employee. Leaves the HR record intact. Returns rows deleted.
    """
    rows = Database.query(
        "SELECT COUNT(*) AS n FROM face_embeddings WHERE employee_fk = ?",
        (db_id,),
    )
    n = rows[0]["n"] if rows else 0
    Database.execute(
        "DELETE FROM face_embeddings WHERE employee_fk = ?", (db_id,)
    )
    Database.execute(
        "UPDATE employees SET consent_given = 0 WHERE id = ?", (db_id,)
    )
    sec.audit(actor, "delete_biometrics", str(db_id), f"{n} templates erased")
    return n


def delete_employee(db_id: int, actor: str = "admin") -> None:
    """Full erasure - employee + embeddings (attendance cascades in FK)."""
    emp = get_employee_by_id(db_id)
    Database.execute("DELETE FROM employees WHERE id = ?", (db_id,))
    if emp:
        sec.audit(actor, "delete_employee", emp.get("employee_id", str(db_id)),
                  "permanent deletion")
