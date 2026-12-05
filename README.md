# 🧑‍💼 SmartFace — AI-Powered Face Recognition Attendance & Login/Logout Management System

A complete, production-style attendance management application that
identifies registered employees through a **live webcam feed** and
automatically records check-ins, check-outs, and working hours — built
with Python, OpenCV, NumPy, deep learning (SFace embeddings), SQLite/MySQL,
Streamlit, Pandas and Plotly.

---

## 1. Project Overview

Traditional attendance methods — swipe cards, PINs, paper registers —
can be shared, forgotten, or forged. **SmartFace** replaces them with
biometric face recognition: an employee simply looks at the camera, the
system verifies their identity *and liveness*, and the attendance
state machine does the rest.

### Problem statement
Manual attendance is error-prone and enables **buddy punching**
(one employee checking in for another). The system must therefore:

1. uniquely and securely identify each employee from their face,
2. resist spoofing with photos or replayed media,
3. enforce one check-in and one check-out per person per day,
4. produce auditable daily / monthly / departmental reports.

### Objectives
- Face registration with informed consent and duplicate prevention
- Real-time detection, recognition, and liveness verification
- Check-in / check-out state machine with duplicate prevention
- Admin dashboard, analytics, CSV/Excel exports, audit logs
- Encrypted biometric storage (GDPR-style erasure support)

---

## 2. Technologies Used & Where

| Technology | Role | Where implemented |
|---|---|---|
| **Python 3.13** | Core language | entire project |
| **OpenCV 5** | Webcam I/O, drawing, Haar fallback, CNN inference (`FaceDetectorYN`, `FaceRecognizerSF`) | `modules/face_detection.py`, `modules/face_recognition.py` |
| **NumPy** | Image arrays, matrix ops, embedding vector maths (L2 norm, cosine similarity, matmul gallery search) | `utils/embedding_utils.py`, `utils/preprocessing.py` |
| **Deep Learning (SFace CNN)** | Maps each aligned 112×112 face to a 128-D embedding | `modules/face_recognition.py` (model: OpenCV Zoo SFace) |
| **Deep Learning (YuNet CNN)** | Face detection + 5 landmarks | `modules/face_detection.py` |
| **Machine Learning** | Nearest-neighbour identification, threshold-based verification, template averaging (class centroid), precision/recall/FAR/FRR evaluation | `utils/embedding_utils.py`, `modules/reports.py` |
| **Liveness / anti-spoofing** | Texture (Laplacian variance), colour variance, micro-motion tracking | `modules/liveness_detection.py` |
| **SQLite / MySQL** | Employees, embeddings, attendance, admin users, recognition logs, audit logs | `database/schema.sql`, `database/db_connection.py` |
| **Streamlit** | Web dashboard, login, live camera UI | `app.py` |
| **Pandas / Plotly / Matplotlib** | Reports, aggregations, interactive charts | `modules/reports.py` |
| **bcrypt / cryptography (Fernet)** | Password hashing, AES encryption of embeddings at rest | `utils/security.py` |

### How AI/ML/DL fit together (pipeline)

```
webcam frame
   │
   ▼
[1] DETECT   YuNet CNN → bbox + 5 landmarks           (deep learning)
   │
   ▼
[2] PREPROCESS  alignCrop 112×112 + quality gates      (OpenCV/NumPy)
   │
   ▼
[3] EMBED    SFace CNN → 128-D unit vector             (deep learning)
   │
   ▼
[4] MATCH    cosine similarity vs enrolled gallery     (machine learning)
   │            ≥ 0.363 → identity, else "Unknown Person – Access Denied"
   ▼
[5] LIVENESS texture + colour + micro-motion gates    (anti-spoofing)
   │
   ▼
[6] STATE MACHINE check-in / check-out / duplicate     (business logic)
   │
   ▼
[7] DB + DASHBOARD SQLite + Pandas + Plotly           (reporting)
```

---

## 3. System Architecture & Project Structure

```
face_attendance_system/
├── app.py                     # Streamlit UI (login, dashboard, live feed…)
├── config.py                  # all thresholds/paths/business rules
├── requirements.txt
├── database/
│   ├── db_connection.py       # SQLite/MySQL factory, context manager
│   └── schema.sql             # tables + FKs + constraints
├── modules/
│   ├── face_detection.py      # YuNet (Haar fallback) + drawing
│   ├── face_recognition.py    # SFace embeddings + gallery matcher
│   ├── face_registration.py   # consent, dedupe, capture, storage
│   ├── liveness_detection.py  # passive + active anti-spoofing
│   ├── live_recognition.py    # frame loop engine (UI-agnostic)
│   ├── attendance.py          # check-in/out state machine + manual entry
│   ├── employee_management.py # CRUD + biometric erasure
│   └── reports.py             # Pandas/Plotly analytics + exports + metrics
├── models/                    # pretrained ONNX models (already present)
│   ├── face_detection_yunet_2023mar.onnx
│   ├── face_recognition_sface_2021dec.onnx
│   └── model_instructions.md  # download & verification instructions
├── utils/
│   ├── preprocessing.py       # quality gates (blur/exposure/size)
│   ├── embedding_utils.py     # cosine similarity, centroids, NN search
│   └── security.py            # bcrypt, Fernet, audit, validation
├── tests/
│   ├── test_system.py         # 33 pytest unit/integration tests
│   ├── pipeline_smoke_test.py # end-to-end test with real photos
│   └── *.jpg                  # real test face images
├── data/                      # SQLite database (auto-created)
├── keys/                      # Fernet key (auto-generated, keep secret!)
├── exports/                   # CSV / Excel reports
└── assets/
```

### Database design

| Table | Purpose | Key constraints |
|---|---|---|
| `employees` | HR record + consent flag | PK, unique `employee_id`, unique `email` |
| `face_embeddings` | **encrypted** 128-D templates | FK→employees `ON DELETE CASCADE` |
| `attendance` | one row per employee per day | FK, `UNIQUE(employee_fk, date)` ← duplicate prevention |
| `admin_users` | bcrypt-hashed admins + lockout | unique username, role check |
| `recognition_logs` | every recognition event | FK, drives precision/recall/FAR/FRR |
| `audit_logs` | admin/security actions | append-only trail |

### Check-in / check-out state machine

```
(no record) ──recognised──▶ login_time set, status = Present|Late
(logged in) ──recognised──▶ logout_time set, hours computed, Completed|Half Day
(completed) ──recognised──▶ ignored (duplicate) — no new rows, ever
```

A per-person **30-second cooldown** additionally prevents the same face
triggering multiple actions while standing in front of the camera.

---

## 4. Installation & Running (Windows)

### Prerequisites
- Python 3.10+ (developed on 3.13)
- A working webcam
- ~150 MB free disk space

### Steps

```powershell
cd face_attendance_system

# 1. install dependencies
python -m pip install -r requirements.txt

# 2. (models are already included; on another machine download them
#    per models/model_instructions.md)

# 3. initialise the database (also happens automatically on first run)
python database\db_connection.py

# 4. run the tests (optional but recommended)
python -m pytest tests\test_system.py -v
python tests\pipeline_smoke_test.py

# 5. launch the app
streamlit run app.py
```

Browser: **http://localhost:8501** — sign in with `admin / Admin@123`
*(change this immediately; see Security below)*.

### First demo walkthrough (interview-ready)
1. **Register Employee** — fill the form, tick consent, capture 15 face
   images (turn slightly between captures).
2. **Live Recognition** — press *Start recognition session*; look at the
   camera. First sighting = **check-in** (name, ID, time, status shown).
3. Run it again later — second sighting = **check-out** with computed
   working hours.
4. Show an unregistered colleague — the system displays
   **"Unknown Person – Access Denied"**.
5. Hold a **printed photo** of a registered person — micro-motion and
   texture liveness checks block it.
6. Open the **Dashboard** for KPI cards and Plotly charts; export
   attendance to CSV/Excel from the **Attendance** page.

### Using MySQL instead of SQLite
1. `pip install mysql-connector-python`
2. Create the database: `CREATE DATABASE face_attendance;`
3. In `config.py` set `USE_MYSQL = True` and fill `MYSQL = {...}`.

---

## 5. Security Features

- **Admin authentication** with **bcrypt** hashing (cost 12).
- **Brute-force lockout**: 5 failed logins → 15-minute lock.
- **Role-based access**: `admin` (full) vs `hr` (read-only corrections).
- **Embeddings encrypted at rest** with Fernet (AES-128-CBC + HMAC);
  the key lives in `keys/` and never enters the database or logs.
- **No raw face images** are stored permanently — only embeddings.
- **Consent required** before biometric enrolment; one-click
  **biometric erasure** (right to be removed) per employee.
- **Liveness / anti-spoofing**: Laplacian texture, colour variance and
  landmark micro-motion analysis (a still photo produces near-zero
  motion variance).
- **Duplicate prevention** at DB level (`UNIQUE(employee_fk, date)`).
- **Parameterised SQL everywhere** — no string interpolation.
- **Input validation** for IDs, emails, dates, times.
- **Audit logs** for logins, corrections, deletions.
- **Manual attendance correction** for admins when recognition fails
  (logged, with reason note).

---

## 6. Testing Results (measured, not claimed)

Run on 2026-12-05, Python 3.13.3, Windows, CPU-only:

| Scenario | Result |
|---|---|
| Employee registration + consent + duplicate guard | ✅ 33/33 pytest |
| Registered-face recognition (4 identities, real photos) | ✅ genuine cosine sim = 1.000 (same photo, re-detected) |
| Unknown face rejected (Einstein vs others' gallery) | ✅ best impostor sim **0.353 < 0.363** → correctly UNKNOWN |
| Check-in / check-out lifecycle | ✅ 10.6 h computed, status Completed |
| Duplicate check-in / check-out prevention | ✅ blocked at state machine + DB constraint |
| Repeated recognition after completion | ✅ ignored, single row per day |
| Static photo liveness rejection | ✅ motion std ≈ 0.000 < 0.012 |
| Simulated live micro-motion | ✅ motion std ≈ 0.05 > 0.012 |
| DB connection failure | ✅ clean `OperationalError` propagation |
| Report generation (CSV + Excel) | ✅ files produced, non-empty |
| Embedding encryption round-trip | ✅ unit-norm vector recovered |
| Admin auth + lockout + bad passwords | ✅ |

**Unit + integration: 33/33 passed.** Full pipeline smoke test: passed.

### Recognition performance metrics
The **Recognition Metrics** page computes **precision, recall, FAR
(false acceptance rate) and FRR (false rejection rate)** live from the
`recognition_logs` table. With the verified SFace threshold (0.363) and
the impostor test above, the measured FAR on the test set is **0**
(0 false accepts / 1 impostor trial) — a small sample; real deployments
should evaluate on hundreds of identities. **We explicitly do not claim
100% accuracy**: accuracy depends on enrolment quality, lighting, and
camera resolution. Liveness gating and admin manual correction cover the
residual cases.

---

## 7. Limitations & Future Enhancements

- Liveness is heuristic (texture + micro-motion); a *replayed video* of
  the enrolled person can still pass motion checks. Production fix:
  depth camera / NIR sensor or challenge-response (blink on command).
- 1:1 laptop CPU demo scale; for hundreds of employees use an ANN index
  (FAISS) over the gallery.
- Future: email/Slack notifications, shift rosters, multi-camera
  support, ArcFace/LargeFace model swap, MySQL on a server, dockerized
  deployment, GDPR data-retention automation.

## 8. License & Credits

- Models: [OpenCV Zoo](https://github.com/opencv/opencv_zoo)
  (YuNet, SFace — Apache-2.0).
- Test portraits: public-domain historical photographs.
