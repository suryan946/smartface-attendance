"""
Central configuration for the Face Recognition Attendance System.

Every tunable parameter (thresholds, model paths, database location,
security settings) lives here so the rest of the codebase never hard-codes
magic numbers.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
KEYS_DIR = PROJECT_ROOT / "keys"
EXPORTS_DIR = PROJECT_ROOT / "exports"
DB_PATH = DATA_DIR / "attendance_system.db"

for _d in (DATA_DIR, MODELS_DIR, KEYS_DIR, EXPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Pretrained deep-learning models (ONNX, from the official OpenCV Zoo)
# ---------------------------------------------------------------------------
# Face DETECTION model - YuNet (CNN, 5-point landmarks, ~5.7 MB)
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
# Face RECOGNITION model - SFace (CNN, 128-d embeddings, ~37 MB)
SFACE_MODEL_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

# Haar cascade fallback (ships with OpenCV) when YuNet is unavailable.
HAAR_CASCADE_PATH = cv2_haar = None  # resolved lazily from cv2.data

# ---------------------------------------------------------------------------
# Recognition parameters (ML / similarity matching)
# ---------------------------------------------------------------------------
# SFace cosine-similarity verification threshold published by the OpenCV Zoo:
# pairs with cosine similarity >= 0.363 are considered the same person.
RECOGNITION_THRESHOLD = 0.363        # minimum cosine similarity to accept
DUPLICATE_REGISTRATION_THRESHOLD = 0.50  # similarity above which a new face is
                                         # considered already registered
EMBEDDING_SIZE = 128                  # SFace output dimension
MIN_FACE_SIZE_PX = 80                 # ignore faces smaller than this (pixels)
DETECTION_SCORE_THRESHOLD = 0.6       # YuNet confidence threshold

# Liveness (anti-spoofing) parameters - see modules/liveness_detection.py
LIVENESS_LAPLACIAN_VAR_MIN = 8.0      # texture sharpness floor for a real face
LIVENESS_MOTION_FRAMES = 12          # frames used for micro-motion analysis
LIVENESS_MOTION_MIN_STD = 0.012 # min landmark movement std (anti-photo)
LIVENESS_COLOR_MIN_STD = 5.0         # min skin-region color variation

# ---------------------------------------------------------------------------
# Registration parameters
# ---------------------------------------------------------------------------
REGISTRATION_NUM_IMAGES = 15         # face images captured per employee
REGISTRATION_CAPTURE_INTERVAL = 0.25 # seconds between captured frames

# ---------------------------------------------------------------------------
# Attendance / business rules
# ---------------------------------------------------------------------------
WORK_START_TIME = "09:00"            # logins after this are 'Late'
WORK_END_TIME = "18:00"
MIN_WORKING_HOURS = 4.0              # below this (with a logout) = 'Half Day'
FULL_DAY_HOURS = 8.0
TIMEZONE = None                      # use server local time

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
# SQLite by default (zero-configuration, perfect for a laptop demo).
# To use MySQL instead: set USE_MYSQL=True, fill in MYSQL_* values and run
#   pip install mysql-connector-python
# The SQL in database/schema.sql uses portable ANSI syntax that works on both.
USE_MYSQL = False
MYSQL = {
    "host": "localhost",
    "port": 3306,
    "user": "attendance_admin",
    "password": "CHANGE_ME",
    "database": "face_attendance",
}

# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------
# Fernet key used to encrypt face embeddings at rest (AES-128-CBC + HMAC).
# Auto-generated on first run and stored in keys/fernet.key (keep this secret).
FERNET_KEY_FILE = KEYS_DIR / "fernet.key"
SESSION_SECRET_FILE = KEYS_DIR / "session_secret.key"
BCRYPT_ROUNDS = 12
MAX_FAILED_LOGINS = 5                # lockout threshold for admin login
LOCKOUT_MINUTES = 15

# Default admin created on first run (change the password immediately).
DEFAULT_ADMIN_USER = "admin"
DEFAULT_ADMIN_PASSWORD = "Admin@123"

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
APP_TITLE = "SmartFace — AI Attendance System"
THEME = {"primary": "#1B2A4A", "accent": "#3B82F6"}
