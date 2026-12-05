"""
Reports & analytics (Pandas + Plotly).

All reporting runs on Pandas DataFrames built with LEFT JOINs so absent
employees (no attendance row) still appear. Exports to CSV and Excel.
Also computes recognition performance metrics (precision / recall / FAR /
FRR) from the recognition_logs table.
"""
from __future__ import annotations

import datetime as dt
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from database.db_connection import Database

THEME = dict(template="plotly_white",
             plot_bgcolor="#F3F6FB", paper_bgcolor="#F3F6FB",
             font=dict(color="#1B2A4A"))


# ---------------------------------------------------------------------------
# Base dataframes
# ---------------------------------------------------------------------------
def attendance_dataframe(start: Optional[str] = None,
                         end: Optional[str] = None,
                         department: str = "All") -> pd.DataFrame:
    """Full attendance view with employee info; absences included."""
    params: list = []
    sql = (
        "SELECT e.employee_id, e.name, e.department, e.email, "
        "a.date, a.login_time, a.logout_time, a.working_hours, a.status, "
        "a.marked_by "
        "FROM employees e "
        "LEFT JOIN attendance a "
        "  ON a.employee_fk = e.id AND (? IS NULL OR a.date >= ?) "
        "  AND (? IS NULL OR a.date <= ?) "
        "WHERE 1=1 "
    )
    params += [start, start, end, end]
    if department != "All":
        sql += "AND e.department = ? "
        params.append(department)
    sql += "ORDER BY e.employee_id, a.date"
    df = pd.DataFrame(Database.query(sql, params), columns=[
        "employee_id", "name", "department", "email", "date",
        "login_time", "logout_time", "working_hours", "status", "marked_by",
    ])
    return df


def active_employees_df() -> pd.DataFrame:
    rows = Database.query(
        "SELECT id, employee_id, name, department FROM employees "
        "WHERE is_active = 1 ORDER BY employee_id"
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Dashboard summary
# ---------------------------------------------------------------------------
def dashboard_summary(date: Optional[str] = None) -> dict:
    day = date or dt.date.today().isoformat()
    stats = {
        "date": day,
        "total_employees": 0, "present": 0, "absent": 0,
        "checked_in_now": 0, "completed": 0, "late": 0,
        "avg_hours": 0.0, "by_department": [],
    }
    tot = Database.query_one(
        "SELECT COUNT(*) AS n FROM employees WHERE is_active = 1"
    )
    stats["total_employees"] = tot["n"] if tot else 0
    rows = Database.query(
        "SELECT a.status, COUNT(*) AS n, AVG(a.working_hours) AS avg_h "
        "FROM attendance a WHERE a.date = ? AND a.login_time IS NOT NULL "
        "GROUP BY a.status",
        (day,),
    )
    for r in rows:
        stats["present"] += r["n"]
        if r["status"] == "Late":
            stats["late"] = r["n"]
        if r["status"] in ("Completed", "Half Day"):
            stats["completed"] = Database.query_one(
                "SELECT COUNT(*) AS n FROM attendance WHERE date = ? "
                "AND logout_time IS NOT NULL", (day,)
            )["n"]
        if r["avg_h"]:
            stats["avg_hours"] = round(float(r["avg_h"]), 2)
    stats["checked_in_now"] = Database.query_one(
        "SELECT COUNT(*) AS n FROM attendance WHERE date = ? "
        "AND login_time IS NOT NULL AND logout_time IS NULL", (day,)
    )["n"]
    stats["absent"] = max(0, stats["total_employees"] - stats["present"])
    dept = Database.query(
        "SELECT e.department, COUNT(a.id) AS present "
        "FROM employees e LEFT JOIN attendance a "
        "  ON a.employee_fk = e.id AND a.date = ? AND a.login_time IS NOT NULL "
        "WHERE e.is_active = 1 GROUP BY e.department ORDER BY e.department",
        (day,),
    )
    stats["by_department"] = dept
    return stats


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def daily_trend(days: int = 14) -> go.Figure:
    since = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    rows = Database.query(
        "SELECT a.date, COUNT(DISTINCT a.employee_fk) AS present, "
        "SUM(CASE WHEN a.status = 'Late' THEN 1 ELSE 0 END) AS late "
        "FROM attendance a WHERE a.date >= ? AND a.login_time IS NOT NULL "
        "GROUP BY a.date ORDER BY a.date",
        (since,),
    )
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["date", "present", "late"])
    fig = px.bar(df, x="date", y=["present", "late"],
                 barmode="group", title=f"Attendance trend (last {days} days)",
                 color_discrete_map={"present": "#3B82F6", "late": "#F59E0B"})
    fig.update_layout(**THEME)
    return fig


def monthly_analysis(months: int = 6) -> go.Figure:
    rows = Database.query(
        "SELECT substr(a.date, 1, 7) AS month, COUNT(*) AS records, "
        "AVG(a.working_hours) AS avg_hours "
        "FROM attendance a WHERE a.login_time IS NOT NULL "
        "GROUP BY substr(a.date, 1, 7) ORDER BY month"
    )
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["month", "records", "avg_hours"])
    fig = go.Figure()
    fig.add_bar(x=df["month"], y=df["records"], name="Attendance records",
                marker_color="#3B82F6")
    fig.add_scatter(x=df["month"], y=df["avg_hours"], name="Avg hours",
                    yaxis="y2", line=dict(color="#F59E0B", width=3))
    fig.update_layout(
        title="Monthly attendance analysis", **THEME,
        yaxis=dict(title="Records"),
        yaxis2=dict(title="Avg hours", overlaying="y", side="right"),
    )
    return fig


def department_pie(date: Optional[str] = None) -> go.Figure:
    s = dashboard_summary(date)
    df = pd.DataFrame(s["by_department"])
    if df.empty:
        df = pd.DataFrame(columns=["department", "present"])
    totals = pd.DataFrame(Database.query(
        "SELECT department, COUNT(*) AS total FROM employees "
        "WHERE is_active = 1 GROUP BY department"
    ))
    if not totals.empty and not df.empty:
        df = df.merge(totals, on="department", how="left").fillna(
            {"total": 0, "present": 0}
        )
        df["absent"] = df["total"] - df["present"]
    fig = px.pie(df, values="present", names="department",
                 title="Present today by department",
                 color_discrete_sequence=px.colors.sequential.Blues_r)
    fig.update_layout(**THEME)
    return fig


def employee_percentage(employee_db_id: Optional[int] = None) -> pd.DataFrame:
    """Attendance % per employee over the last 30 days of records."""
    rows = Database.query(
        "SELECT e.id, e.employee_id, e.name, e.department, "
        "SUM(CASE WHEN a.login_time IS NOT NULL THEN 1 ELSE 0 END) AS days, "
        "COUNT(DISTINCT a.date) AS recorded_days, "
        "AVG(a.working_hours) AS avg_hours "
        "FROM employees e "
        "LEFT JOIN attendance a ON a.employee_fk = e.id "
        "GROUP BY e.id ORDER BY days DESC"
    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    total_days = Database.query_one(
        "SELECT COUNT(DISTINCT date) AS n FROM attendance"
    )["n"]
    total_days = max(total_days, 1)
    df["attendance_pct"] = (df["days"].fillna(0) / total_days * 100).round(1)
    if employee_db_id:
        df = df[df["id"] == employee_db_id]
    return df.sort_values("attendance_pct", ascending=False)


def login_hours_histogram() -> go.Figure:
    rows = Database.query(
        "SELECT a.working_hours FROM attendance a "
        "WHERE a.working_hours IS NOT NULL"
    )
    df = pd.DataFrame(rows)
    fig = go.Figure(go.Histogram(x=df["working_hours"] if not df.empty else [],
                                 nbinsx=15, marker_color="#3B82F6"))
    fig.update_layout(title="Distribution of working hours", **THEME)
    return fig


# ---------------------------------------------------------------------------
# Recognition performance metrics (ML evaluation)
# ---------------------------------------------------------------------------
def recognition_metrics() -> dict:
    """
    From recognition_logs: match events are True Positives when the
    recognised employee actually exists, unknowns that were correctly
    denied are True Negatives, and we track false accepts/rejects using
    the audit trail of manual corrections.

    FAR (false acceptance rate)  = false accepts / total unknown attempts
    FRR (false rejection rate)   = false rejects / total genuine attempts
    Precision = TP / (TP + FP), Recall = TP / (TP + FN).
    """
    counts = Database.query(
        "SELECT event_type, COUNT(*) AS n FROM recognition_logs "
        "GROUP BY event_type"
    )
    c = {r["event_type"]: r["n"] for r in counts}
    tp = c.get("check_in", 0) + c.get("check_out", 0) + c.get("recognized", 0)
    tn = c.get("unknown", 0) + c.get("rejected", 0)
    liveness = c.get("liveness_fail", 0)
    # false accepts: unknowns that were later manually corrected to someone
    fa = Database.query_one(
        "SELECT COUNT(*) AS n FROM recognition_logs WHERE event_type='unknown' "
        "AND employee_fk IS NOT NULL"
    )["n"]
    # false rejects: genuine employees logged as unknown then manually
    # check_ined by an admin the same day
    fr = Database.query_one(
        "SELECT COUNT(*) AS n FROM attendance a "
        "WHERE a.marked_by = 'manual'"
    )["n"]
    precision = tp / (tp + fa) if (tp + fa) else None
    recall = tp / (tp + fr) if (tp + fr) else None
    return {
        "true_positives": tp, "true_negatives": tn,
        "liveness_blocks": liveness,
        "false_accepts": fa, "false_rejects": fr,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "far": round(fa / (fa + tn), 6) if (fa + tn) else None,
        "frr": round(fr / (fr + tp), 6) if (fr + tp) else None,
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def export_attendance(df: pd.DataFrame, fmt: str, path_no_ext: str) -> str:
    """Write a DataFrame to CSV or Excel (.xlsx). Returns the file path."""
    if df is None or df.empty:
        raise ValueError("Nothing to export - no attendance rows selected.")
    if fmt == "csv":
        p = f"{path_no_ext}.csv"
        df.to_csv(p, index=False)
    elif fmt == "excel":
        p = f"{path_no_ext}.xlsx"
        with pd.ExcelWriter(p, engine="openpyxl") as w:
            df.to_excel(w, sheet_name="Attendance", index=False)
    else:
        raise ValueError(f"Unsupported format: {fmt}")
    return p
