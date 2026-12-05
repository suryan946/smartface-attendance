-- =========================================================================
-- Face Attendance System - relational schema (portable ANSI SQL, works on
-- SQLite and MySQL; type names chosen accordingly).
--
-- Tables:
--   admin_users      - administrator accounts (hashed passwords)
--   employees        - registered people
--   face_embeddings  - encrypted biometric templates (1..N per employee)
--   attendance       - daily check-in / check-out records
--   recognition_logs - every recognition event (audit + performance metrics)
--   audit_logs       - security/admin action trail
-- =========================================================================

CREATE TABLE IF NOT EXISTS admin_users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      VARCHAR(50)  NOT NULL UNIQUE,
    password_hash VARCHAR(100) NOT NULL,
    role          VARCHAR(20)  NOT NULL DEFAULT 'admin'
                  CHECK (role IN ('admin', 'hr')),
    full_name     VARCHAR(100),
    failed_logins INTEGER DEFAULT 0,
    locked_until  DATETIME,
    created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS employees (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id   VARCHAR(20)  NOT NULL UNIQUE,          -- e.g. EMP001
    name          VARCHAR(100) NOT NULL,
    department    VARCHAR(50)  NOT NULL,
    email         VARCHAR(100) NOT NULL UNIQUE,
    role          VARCHAR(50),
    consent_given INTEGER      NOT NULL DEFAULT 0
                  CHECK (consent_given IN (0, 1)),      -- biometric consent (GDPR)
    is_active     INTEGER      NOT NULL DEFAULT 1,
    created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Embeddings are stored ENCRYPTED (Fernet, AES-128-CBC+HMAC) - never raw.
CREATE TABLE IF NOT EXISTS face_embeddings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_fk   INTEGER NOT NULL,
    embedding_enc BLOB    NOT NULL,                      -- encrypted 128-d vector
    created_at    DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (employee_fk) REFERENCES employees(id) ON DELETE CASCADE
);

-- One row per employee per day; login_time/logout_time act as the
-- check-in/check-out state machine.
CREATE TABLE IF NOT EXISTS attendance (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_fk   INTEGER NOT NULL,
    date          VARCHAR(10) NOT NULL,                  -- YYYY-MM-DD
    login_time    DATETIME,
    logout_time   DATETIME,
    working_hours REAL,
    status        VARCHAR(15) NOT NULL DEFAULT 'Present'
                  CHECK (status IN ('Present', 'Late', 'Half Day', 'Absent',
                                    'Completed', 'Manual')),
    marked_by     VARCHAR(20) NOT NULL DEFAULT 'system'
                  CHECK (marked_by IN ('system', 'manual')),
    notes         TEXT,
    UNIQUE (employee_fk, date),                          -- duplicate prevention
    FOREIGN KEY (employee_fk) REFERENCES employees(id) ON DELETE CASCADE
);

-- Every recognition attempt: used for audit and to compute
-- precision / recall / FAR / FRR.
CREATE TABLE IF NOT EXISTS recognition_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_fk   INTEGER,                                -- NULL = unknown face
    event_time    DATETIME DEFAULT CURRENT_TIMESTAMP,
    event_type   VARCHAR(20) NOT NULL
                  CHECK (event_type IN ('check_in', 'check_out',
                                        'recognized', 'unknown', 'rejected',
                                        'liveness_fail')),
    similarity    REAL,
    liveness_ok   INTEGER,
    snapshot_enc  BLOB,
    FOREIGN KEY (employee_fk) REFERENCES employees(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    actor      VARCHAR(50),
    action     VARCHAR(50) NOT NULL,
    target     VARCHAR(100),
    details    TEXT,
    ip_address VARCHAR(45),
    event_time DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_att_employee_date ON attendance(employee_fk, date);
CREATE INDEX IF NOT EXISTS idx_recog_time       ON recognition_logs(event_time);
CREATE INDEX IF NOT EXISTS idx_recog_employee    ON recognition_logs(employee_fk);
