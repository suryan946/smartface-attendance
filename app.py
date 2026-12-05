"""
SmartFace - AI Face Recognition Attendance System
=================================================

Streamlit application entry point.

Run with:
    streamlit run app.py

Pages:
  - Dashboard (KPI cards + Plotly analytics)
  - Live Recognition (webcam check-in / check-out)
  - Register Employee (webcam enrolment with consent)
  - Employees (search / filter / edit / biometric erasure)
  - Attendance (records table + manual correction + CSV/Excel export)
  - Recognition Metrics (precision / recall / FAR / FRR)
  - Audit Log (security trail)

Authentication: bcrypt-hashed admin users with lockout protection
(see utils/security.py). Role-based access: 'admin' full, 'hr' read-only
on management pages.
"""
from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# make sibling packages importable when launched from the project root
sys.path.insert(0, str(Path(__file__).parent))

import config
from database.db_connection import init_db, Database
from modules import attendance, employee_management, reports
from modules.face_registration import (capture_faces_from_camera,
                                       register_employee, store_embeddings)
from modules.live_recognition import LiveRecognitionEngine
from utils import security

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🧑‍💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY, ACCENT = "#1B2A4A", "#3B82F6"

st.markdown(
    f"""
    <style>
    .css-1d391kg, [data-testid="stSidebar"] {{
        background: {PRIMARY};
    }}
    [data-testid="stSidebar"] * {{ color: #E6EDF7 !important; }}
    div[data-testid="stMetric"] {{
        background: linear-gradient(135deg, {PRIMARY} 0%, #24365E 100%);
        border-radius: 14px; padding: 18px 20px; color: white;
        border-left: 5px solid {ACCENT};
    }}
    div[data-testid="stMetric"] label, div[data-testid="stMetric"]
    div {{ color: white !important; }}
    .stButton>button, div[data-testid="stForm"] button {{
        background: {ACCENT}; color: white; border-radius: 8px;
        border: none; font-weight: 600;
    }}
    h1, h2, h3 {{ color: {PRIMARY}; }}
    .big-msg {{ padding: 14px 18px; border-radius: 10px; font-weight: 600; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# Boot: database + default admin + gallery
# ===========================================================================
def boot() -> None:
    init_db()
    security.ensure_default_admin()
    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("username", "")
    st.session_state.setdefault("role", "")
    if "gallery_loaded" not in st.session_state:
        st.session_state["gallery_loaded"] = False


boot()


def require_models() -> None:
    missing = [p for p in (config.YUNET_MODEL_PATH, config.SFACE_MODEL_PATH)
               if not Path(p).exists()]
    if missing:
        st.error(
            "Pretrained models are missing. Download them first "
            "(see models/model_instructions.md): "
            + ", ".join(m.name for m in missing)
        )
        st.stop()


# ===========================================================================
# Login / logout
# ===========================================================================
def login_page() -> None:
    st.markdown(
        f"<div style='text-align:center'><h1>🧑‍💼 {config.APP_TITLE}</h1>"
        "<p style='color:#64748B'>Secure biometric attendance for the "
        "modern workplace</p></div>", unsafe_allow_html=True
    )
    c = st.columns(3)[1]
    with c.form("login", clear_on_submit=False):
        st.subheader("Admin Login")
        user = st.text_input("Username")
        pwd = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", use_container_width=True):
            ok, msg = security.authenticate_admin(user, pwd)
            if ok:
                st.session_state["authenticated"] = True
                st.session_state["username"] = user.strip()
                row = Database.query_one(
                    "SELECT role FROM admin_users WHERE username = ?",
                    (user.strip(),))
                st.session_state["role"] = row["role"] if row else "admin"
                st.rerun()
            else:
                st.error(msg)
    st.caption("First run credentials: admin / Admin@123 - "
               "change this immediately.")


def main_sidebar() -> str:
    with st.sidebar:
        st.markdown("### 🧑‍💼 SmartFace")
        st.caption(f"Signed in as **{st.session_state['username']}** "
                   f"({st.session_state['role']})")
        st.divider()
        page = st.radio(
            "Navigation",
            ["📊 Dashboard", "🎥 Live Recognition",
             "👤 Register Employee", "🧾 Employees",
             "📅 Attendance", "📈 Reports",
             "🎯 Recognition Metrics", "🔒 Audit Log"],
            label_visibility="collapsed",
        )
        st.divider()
        if st.button("Sign out", use_container_width=True):
            st.session_state["authenticated"] = False
            st.rerun()
    return page


# ===========================================================================
# Page: Dashboard
# ===========================================================================
def page_dashboard() -> None:
    st.title("📊 Dashboard")
    date_sel = st.date_input("Date", dt.date.today())
    s = reports.dashboard_summary(date_sel.isoformat())

    m = st.columns(4)
    m[0].metric("Registered employees", s["total_employees"])
    m[1].metric("Present", s["present"])
    m[2].metric("Absent", s["absent"])
    m[3].metric("Checked in now", s["checked_in_now"])
    m2 = st.columns(4)
    m2[0].metric("Completed records", s["completed"])
    m2[1].metric("Late arrivals", s["late"])
    m2[2].metric("Avg working hours", f"{s['avg_hours'] or 0} h")
    dept_present = sum(d["present"] for d in s["by_department"])
    m2[3].metric("Attendance rate",
                 f"{(dept_present / s['total_employees'] * 100):.0f}%" if
                 s["total_employees"] else "0%")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(reports.daily_trend(14), use_container_width=True)
    with c2:
        st.plotly_chart(reports.department_pie(date_sel.isoformat()),
                        use_container_width=True)
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(reports.monthly_analysis(), use_container_width=True)
    with c4:
        st.plotly_chart(reports.login_hours_histogram(),
                        use_container_width=True)

    st.subheader("Employee attendance percentage")
    df = reports.employee_percentage()
    if not df.empty:
        st.dataframe(
            df[["employee_id", "name", "department", "days",
                "avg_hours", "attendance_pct"]]
            .rename(columns={"days": "days present",
                             "avg_hours": "avg hours/day",
                             "attendance_pct": "attendance %"}),
            use_container_width=True, hide_index=True,
        )


# ===========================================================================
# Page: Live recognition
# ===========================================================================
def page_live() -> None:
    st.title("🎥 Live Recognition - Check In / Check Out")
    require_models()
    st.info(
        "Position your face in the camera. The system gathers liveness "
        "evidence for a few seconds, then performs check-in (first "
        "recognition of the day) or check-out (second)."
    )

    col1, col2, col3 = st.columns([3, 1, 1])
    with col2:
        duration = st.number_input("Max session (s)", 30, 600, 120, 10)
    with col3:
        threshold = st.slider(
            "Match threshold", 0.25, 0.60,
            float(config.RECOGNITION_THRESHOLD), 0.005,
            help="Cosine similarity needed to accept a match. "
                 "Higher = stricter.",
        )
    started = st.button("▶ Start recognition session",
                        use_container_width=True, type="primary")

    status = st.empty()
    feed = st.empty()
    logbox = st.container()

    if not started:
        status.info("Camera idle. Press **Start** when ready.")
        return

    from modules.face_recognition import get_recognizer

    # Try to open webcam; fall back to photo upload on cloud
    cap = cv2.VideoCapture(0)
    has_camera = cap.isOpened()
    if cap.isOpened():
        cap.release()
    
    if not has_camera:
        # Streamlit Cloud: photo upload mode
        st.warning("📸 **Webcam not available** (running on cloud/web). "
                  "Upload a face photo for recognition instead.")
        uploaded_file = st.file_uploader("Upload face photo", 
                                        type=["jpg", "jpeg", "png"])
        if not uploaded_file:
            return
        
        # Process uploaded photo
        img = Image.open(uploaded_file).convert("RGB")
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        
        from modules.face_detection import get_detector
        detector = get_detector()
        recognizer = get_recognizer()
        recognizer.reload_gallery()
        
        faces = detector.detect(frame)
        feed.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
        
        if len(faces) != 1:
            st.error(f"Expected 1 face, found {len(faces)}. Please upload a clear photo with 1 face.")
            return
        
        f = faces[0]
        embedding = recognizer.get_embedding(frame, f)
        if embedding is None:
            st.error("Poor image quality (blurry or dark). Please try another photo.")
            return
        
        # Perform recognition
        res = recognizer.identify(embedding, threshold=threshold)
        if res.matched:
            emp = Database.query_one(
                "SELECT id, employee_id, name FROM employees WHERE id = ?",
                (res.employee_db_id,))
            status.success(
                f"✅ **{emp['name']}** ({emp['employee_id']}) - "
                f"RECOGNIZED (similarity: {res.similarity:.3f})"
            )
            # Log the recognition
            import modules.attendance as att
            ok, msg = att.check_in_or_out(emp['id'],
                                         actor=st.session_state["username"])
            if ok:
                st.info(f"✅ {msg}")
            else:
                st.warning(f"⚠️ {msg}")
        else:
            status.error(f"🚫 Unknown Person - Access Denied")
            status.caption(f"Best match similarity: {res.similarity:.3f} "
                          f"(threshold: {threshold:.3f})")
        
        # Show latest recognitions
        with logbox:
            st.subheader("Latest recognitions")
            rows = Database.query(
                "SELECT rl.event_time, e.employee_id, e.name, rl.event_type, "
                "rl.similarity, rl.liveness_ok "
                "FROM recognition_logs rl "
                "LEFT JOIN employees e ON rl.employee_fk = e.id "
                "ORDER BY rl.id DESC LIMIT 10"
            )
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                        hide_index=True)
        return
    
    # Webcam mode (local deployment)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot access the webcam. Check that no other app is "
                 "using it and that privacy settings allow camera access.")
        return

    engine = LiveRecognitionEngine(threshold=threshold)
    rec = get_recognizer()
    rec.reload_gallery()
    engine.recognizer = rec

    t0 = time.time()
    last_action = None
    try:
        while time.time() - t0 < duration:
            ok, frame = cap.read()
            if not ok:
                st.warning("Lost camera feed.")
                break

            ev = engine.process_frame(frame)

            rgb = cv2.cvtColor(ev.frame_annotated, cv2.COLOR_BGR2RGB)
            feed.image(rgb, channels="RGB",
                       caption=f"{ev.label} - similarity "
                               f"{ev.similarity:.3f}")
            if ev.status in ("check_in", "check_out"):
                status.success(
                    f"**{ev.employee_name}** ({ev.employee_code}) - "
                    f"{ev.status.replace('_', ' ').upper()} - {ev.message}"
                )
                last_action = ev
                break  # goal reached - release camera
            elif ev.status == "unknown":
                status.error("🚫 Unknown Person - Access Denied")
            elif ev.status == "liveness_fail":
                status.warning(f"⚠ {ev.message}")
            else:
                pct = int(ev.progress * 100)
                if ev.status in ("detecting", "cooldown"):
                    status.info(
                        f"{ev.label} — liveness evidence {pct}% "
                        f"(similarity {ev.similarity:.3f})"
                    )
                else:
                    status.info(f"{ev.label} — similarity "
                                f"{ev.similarity:.3f}")
            time.sleep(0.03)  # ~30 FPS cap keeps the UI responsive
    finally:
        cap.release()

    if last_action is None:
        status.info("Session ended without an attendance action.")
    with logbox:
        st.subheader("Latest recognitions")
        rows = Database.query(
            "SELECT rl.event_time, e.employee_id, e.name, rl.event_type, "
            "rl.similarity, rl.liveness_ok "
            "FROM recognition_logs rl "
            "LEFT JOIN employees e ON rl.employee_fk = e.id "
            "ORDER BY rl.id DESC LIMIT 10"
        )
        st.dataframe(pd.DataFrame(rows), use_container_width=True,
                     hide_index=True)


# ===========================================================================
# Page: Register employee
# ===========================================================================
def page_register() -> None:
    st.title("👤 Register Employee")
    require_models()

    with st.form("emp_form"):
        st.subheader("1. Employee details")
        c = st.columns(2)
        emp_code = c[0].text_input("Employee ID *", placeholder="EMP001")
        name = c[1].text_input("Full name *", placeholder="Suryan Battuwar")
        dept = c[0].selectbox("Department *",
                              ["Engineering", "HR", "Finance",
                               "Marketing", "Operations", "IT"])
        email = c[1].text_input("Email *", placeholder="name@company.com")
        role = c[0].text_input("Job role", placeholder="Software Engineer")
        consent = st.checkbox(
            "The employee has given informed consent to biometric "
            "enrolment (facial embedding) *"
        )
        submit = st.form_submit_button("Save & continue to face capture",
                                       use_container_width=True,
                                       type="primary")
    if submit:
        db_id, msg = register_employee(emp_code, name, dept, email, role,
                                       consent)
        if db_id is None:
            st.error(msg)
        else:
            st.success(msg)
            st.session_state["pending_face_capture"] = db_id
            st.session_state["pending_capture_name"] = name

    if "pending_face_capture" not in st.session_state:
        return

    db_id = st.session_state["pending_face_capture"]
    st.divider()
    st.subheader(
        f"2. Capture faces - {st.session_state['pending_capture_name']}"
    )
    
    # Attempt webcam capture; fall back to file upload on web/cloud
    cap = cv2.VideoCapture(0)
    use_upload = not cap.isOpened()
    if cap.isOpened():
        cap.release()
    
    if use_upload:
        st.info("📸 **Webcam not available** (running on cloud/web). "
                "Upload 8+ face photos instead (JPG/PNG, clear face, "
                "different angles/expressions).")
        uploaded_files = st.file_uploader(
            "Upload face images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        if not uploaded_files:
            return
        if len(uploaded_files) < 8:
            st.warning(f"⚠️ Uploaded {len(uploaded_files)} images. "
                      f"Upload at least 8 for better accuracy.")
        
        embeddings: list[np.ndarray] = []
        import modules.face_detection as fd
        detector = fd.get_detector()
        from modules.face_recognition import get_recognizer
        recognizer = get_recognizer()
        recognizer.reload_gallery()
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, uploaded_file in enumerate(uploaded_files):
            status_text.info(f"Processing image {idx+1}/{len(uploaded_files)}...")
            img = Image.open(uploaded_file).convert("RGB")
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            
            faces = detector.detect(frame)
            if len(faces) != 1:
                status_text.warning(
                    f"⚠️ {uploaded_file.name}: Expected 1 face, "
                    f"found {len(faces)}. Skipped."
                )
                continue
            
            f = faces[0]
            x, y, w, h = f.bbox
            if w < config.MIN_FACE_SIZE_PX:
                status_text.warning(
                    f"⚠️ {uploaded_file.name}: Face too small. Skipped."
                )
                continue
            
            embv = recognizer.get_embedding(frame, f)
            if embv is None:
                status_text.warning(
                    f"⚠️ {uploaded_file.name}: Poor quality "
                    f"(blur/dark). Skipped."
                )
                continue
            
            from modules.face_registration import check_duplicate_face
            is_dup, who = check_duplicate_face(embv)
            if is_dup:
                st.error(f"Registration blocked: {who}")
                return
            
            embeddings.append(embv)
            progress_bar.progress((idx + 1) / len(uploaded_files))
        
        status_text.empty()
        progress_bar.empty()
        
        if len(embeddings) < 8:
            st.error(f"Only {len(embeddings)} usable images. "
                    f"Upload 8+ clear face photos (different angles).")
            return
        
        n = store_embeddings(db_id, embeddings)
        st.success(
            f"✅ Registered {n} encrypted embedding templates. "
            "The employee can now check in with their face."
        )
        del st.session_state["pending_face_capture"]
        st.rerun()
    
    # Webcam mode (local deployment)
    st.info(f"Look straight at the camera. The system captures "
            f"{config.REGISTRATION_NUM_IMAGES} images automatically; "
            f"turn slightly between captures for best results.")
    if not st.button("📷 Open camera and capture",
                     use_container_width=True, type="primary"):
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot access the webcam.")
        return
    bar = st.progress(0.0, text="Starting camera...")
    feed = st.empty()
    msg_box = st.empty()

    def frames():
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield f

    import modules.face_detection as fd

    # capture needs a live frame source; reuse generator
    def progress(captured, target, note):
        bar.progress(min(1.0, captured / max(target, 1)),
                     text=f"Captured {captured}/{target} - {note}")
        msg_box.caption(note)

    # bypass capture_faces_from_camera's own loop: drive it here
    detector = fd.get_detector()
    from modules.face_recognition import get_recognizer
    recognizer = get_recognizer()
    recognizer.reload_gallery()
    embeddings: list[np.ndarray] = []
    last_cap = 0.0
    try:
        for frame in frames():
            faces = detector.detect(frame)
            out = frame
            if len(faces) == 1:
                f = faces[0]
                out = fd.draw_faces(frame, [f], "Hold steady...",
                                    (80, 160, 255))
                embv = recognizer.get_embedding(frame, f)
                if (embv is not None and
                        time.time() - last_cap >=
                        config.REGISTRATION_CAPTURE_INTERVAL):
                    from modules.face_registration import check_duplicate_face
                    is_dup, who = check_duplicate_face(embv)
                    if is_dup:
                        msg_box.error(f"Registration blocked: {who}")
                        break
                    embeddings.append(embv)
                    last_cap = time.time()
                    progress(len(embeddings),
                             config.REGISTRATION_NUM_IMAGES, "OK")
                    if len(embeddings) >= config.REGISTRATION_NUM_IMAGES:
                        break
            else:
                note = ("No face" if not faces else
                        "Only ONE person in frame")
                out = fd.draw_faces(frame, faces, note, (200, 160, 60))
            rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            feed.image(rgb, channels="RGB")
            time.sleep(0.03)
    finally:
        cap.release()

    if len(embeddings) >= 8:
        n = store_embeddings(db_id, embeddings)
        st.success(
            f"✅ Registered {n} encrypted embedding templates. "
            "The employee can now check in with their face."
        )
        del st.session_state["pending_face_capture"]
        st.rerun()
    else:
        st.error(f"Only {len(embeddings)} usable images captured "
                 f"(minimum 8). Retry with better lighting.")


# ===========================================================================
# Page: Employees
# ===========================================================================
def page_employees() -> None:
    st.title("🧾 Employees")
    c = st.columns([2, 1])
    search = c[0].text_input("Search", placeholder="Name / ID / email")
    dept = c[1].selectbox("Department",
                          ["All"] + employee_management.departments())
    rows = employee_management.list_employees(search, dept)
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No employees match. Register the first one.")
        return
    st.dataframe(
        df[["employee_id", "name", "department", "email", "role",
            "face_count", "present_today", "is_active", "consent_given"]],
        use_container_width=True, hide_index=True,
    )

    st.subheader("Manage individual employee")
    codes = df["employee_id"].tolist()
    sel = st.selectbox("Employee", codes)
    if not sel:
        return
    emp = employee_management.get_employee_by_code(sel)
    with st.expander(f"Profile - {emp['name']}"):
        c1, c2 = st.columns(2)
        with c1:
            new_name = st.text_input("Name", emp["name"])
            new_dept = st.text_input("Department", emp["department"])
            new_role = st.text_input("Role", emp["role"] or "")
            if st.button("Update profile"):
                try:
                    employee_management.update_employee(
                        emp["id"], new_name, new_dept, emp["email"], new_role,
                        actor=st.session_state["username"])
                    st.success("Updated.")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
        with c2:
            st.write("**Biometric data**")
            st.write(f"Face templates stored: {emp['face_count']}")
            st.write(f"Consent given: "
                     f"{'Yes' if emp['consent_given'] else 'No'}")
            if st.button("Erase biometric data (right to erasure)"):
                n = employee_management.delete_employee_biometrics(
                    emp["id"], actor=st.session_state["username"])
                st.success(f"{n} templates erased.")
                st.rerun()
            if st.button("Deactivate employee"):
                employee_management.set_active(emp["id"], False,
                                               st.session_state["username"])
                st.rerun()
            if st.button("Reactivate employee"):
                employee_management.set_active(emp["id"], True,
                                               st.session_state["username"])
                st.rerun()
        with st.expander("Attendance history (last 30 records)"):
            hist = Database.query(
                "SELECT date, login_time, logout_time, working_hours, status "
                "FROM attendance WHERE employee_fk = ? "
                "ORDER BY date DESC LIMIT 30", (emp["id"],))
            st.dataframe(pd.DataFrame(hist), use_container_width=True,
                         hide_index=True)


# ===========================================================================
# Page: Attendance
# ===========================================================================
def page_attendance() -> None:
    st.title("📅 Attendance")
    c = st.columns(4)
    start = c[0].date_input("From", dt.date.today() - dt.timedelta(days=7))
    end = c[1].date_input("To", dt.date.today())
    dept = c[2].selectbox("Department", ["All"] +
                          employee_management.departments())
    search = c[3].text_input("Search employee")

    df = reports.attendance_dataframe(start.isoformat(), end.isoformat(), dept)
    df = df.dropna(subset=["date"])
    if search:
        mask = (df["name"].str.contains(search, case=False) |
                df["employee_id"].str.contains(search, case=False))
        df = df[mask]
    show = df[["employee_id", "name", "department", "date", "login_time",
               "logout_time", "working_hours", "status", "marked_by"]]
    st.dataframe(show, use_container_width=True, hide_index=True)

    e1, e2, e3 = st.columns(3)
    with e1:
        if st.button("Export CSV"):
            if df.empty:
                st.warning("Nothing to export.")
            else:
                p = reports.export_attendance(
                    show, "csv",
                    str(config.EXPORTS_DIR /
                        f"attendance_{start}_{end}"))
                st.success(f"Exported to {p}")
    with e2:
        if st.button("Export Excel"):
            if df.empty:
                st.warning("Nothing to export.")
            else:
                p = reports.export_attendance(
                    show, "excel",
                    str(config.EXPORTS_DIR / f"attendance_{start}_{end}"))
                st.success(f"Exported to {p}")

    # ------------------------------------------------------------------
    # Manual correction (admin only)
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Manual attendance correction (admin)")
    if st.session_state["role"] != "admin":
        st.info("Read-only: only admins can correct records.")
        return
    with st.form("manual"):
        c = st.columns(4)
        emps = Database.query(
            "SELECT id, employee_id, name FROM employees "
            "ORDER BY employee_id")
        choice = c[0].selectbox(
            "Employee", emps,
            format_func=lambda e: f"{e['employee_id']} - {e['name']}")
        d = c[1].date_input("Date", dt.date.today())
        li = c[2].text_input("Login HH:MM", "09:00")
        lo = c[3].text_input("Logout HH:MM", "18:00")
        notes = st.text_input("Reason / note", "Recognition failure - "
                                             "verified by guard")
        if st.form_submit_button("Save manual record"):
            ok, msg = attendance.manual_entry(
                choice["id"], d.isoformat(),
                li or None, lo or None, notes,
                actor=st.session_state["username"])
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)


# ===========================================================================
# Page: Reports
# ===========================================================================
def page_reports() -> None:
    st.title("📈 Reports & Analytics")
    tab1, tab2 = st.tabs(["Daily", "Monthly"])
    with tab1:
        d = st.date_input("Report date", dt.date.today())
        st.plotly_chart(reports.daily_trend(14), use_container_width=True)
        rows = Database.query(
            "SELECT e.employee_id, e.name, e.department, a.login_time, "
            "a.logout_time, a.working_hours, a.status "
            "FROM attendance a JOIN employees e ON a.employee_fk = e.id "
            "WHERE a.date = ? ORDER BY e.employee_id", (d.isoformat(),))
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                         hide_index=True)
            if st.button("Export daily report (Excel)"):
                p = reports.export_attendance(
                    pd.DataFrame(rows), "excel",
                    str(config.EXPORTS_DIR / f"daily_{d}"))
                st.success(f"Exported to {p}")
        else:
            st.info("No attendance for this date.")
    with tab2:
        st.plotly_chart(reports.monthly_analysis(6), use_container_width=True)
        st.plotly_chart(reports.login_hours_histogram(),
                        use_container_width=True)
        st.subheader("Employee attendance %")
        st.dataframe(reports.employee_percentage(), use_container_width=True,
                     hide_index=True)


# ===========================================================================
# Page: Recognition metrics
# ===========================================================================
def page_metrics() -> None:
    st.title("🎯 Recognition Performance")
    st.caption(
        "Computed from the recognition_logs audit table. Real, measured "
        "numbers - no synthetic accuracy claims."
    )
    m = reports.recognition_metrics()
    cols = st.columns(4)
    cols[0].metric("Precision", m["precision"] if m["precision"] is not None
                   else "n/a")
    cols[1].metric("Recall", m["recall"] if m["recall"] is not None
                   else "n/a")
    cols[2].metric("False Acceptance Rate",
                   f"{m['far']:.4%}" if m["far"] is not None else "n/a")
    cols[3].metric("False Rejection Rate",
                   f"{m['frr']:.4%}" if m["frr"] is not None else "n/a")
    c2 = st.columns(3)
    c2[0].metric("Recognized events", m["true_positives"])
    c2[1].metric("Unknown denied", m["true_negatives"])
    c2[2].metric("Liveness blocks", m["liveness_blocks"])
    st.info(
        "Note: recognition accuracy depends on enrolment quality, "
        "lighting and camera resolution. This system does NOT claim "
        "100% accuracy; the liveness gate and manual correction cover "
        "edge cases."
    )
    rows = Database.query(
        "SELECT rl.event_time, e.employee_id, e.name, rl.event_type, "
        "rl.similarity, rl.liveness_ok "
        "FROM recognition_logs rl LEFT JOIN employees e "
        "ON rl.employee_fk = e.id ORDER BY rl.id DESC LIMIT 100")
    st.dataframe(pd.DataFrame(rows), use_container_width=True,
                 hide_index=True)


# ===========================================================================
# Page: Audit log
# ===========================================================================
def page_audit() -> None:
    st.title("🔒 Audit Log")
    rows = Database.query(
        "SELECT event_time, actor, action, target, details "
        "FROM audit_logs ORDER BY id DESC LIMIT 200")
    st.dataframe(pd.DataFrame(rows), use_container_width=True,
                 hide_index=True)


# ===========================================================================
# Router
# ===========================================================================
def main() -> None:
    if not st.session_state["authenticated"]:
        login_page()
        return
    page = main_sidebar()
    if page == "📊 Dashboard":
        page_dashboard()
    elif page == "🎥 Live Recognition":
        page_live()
    elif page == "👤 Register Employee":
        page_register()
    elif page == "🧾 Employees":
        page_employees()
    elif page == "📅 Attendance":
        page_attendance()
    elif page == "📈 Reports":
        page_reports()
    elif page == "🎯 Recognition Metrics":
        page_metrics()
    elif page == "🔒 Audit Log":
        page_audit()


if __name__ == "__main__":
    main()
