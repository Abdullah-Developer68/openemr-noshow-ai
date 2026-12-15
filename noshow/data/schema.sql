-- Subset of the OpenEMR v7 schema used by the booking workflow (unchanged tables),
-- plus the AI tables designed in Assignment 2.

CREATE TABLE IF NOT EXISTS patient_data (          -- UNCHANGED (subset of columns)
    pid INTEGER PRIMARY KEY,
    fname TEXT NOT NULL,
    lname TEXT NOT NULL,
    DOB TEXT,
    sex TEXT,
    phone_cell TEXT,
    postal_code TEXT,
    scholarship INTEGER DEFAULT 0,
    hypertension INTEGER DEFAULT 0,
    diabetes INTEGER DEFAULT 0,
    alcoholism INTEGER DEFAULT 0,
    handicap INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS users (                  -- UNCHANGED (subset)
    id INTEGER PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('receptionist', 'reviewer', 'admin', 'provider'))
);

CREATE TABLE IF NOT EXISTS openemr_postcalendar_events (   -- MODIFIED: is_overbook_slot
    pc_eid INTEGER PRIMARY KEY AUTOINCREMENT,
    pc_pid INTEGER NOT NULL REFERENCES patient_data(pid),
    pc_aid INTEGER NOT NULL REFERENCES users(id),
    pc_eventDate TEXT NOT NULL,
    pc_startTime TEXT NOT NULL,
    pc_title TEXT NOT NULL,
    pc_apptstatus TEXT NOT NULL DEFAULT 'Scheduled',
    pc_time TEXT NOT NULL,
    sms_reminder INTEGER NOT NULL DEFAULT 1,
    is_overbook_slot INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS ai_appointment_predictions (    -- NEW
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pc_eid INTEGER NOT NULL REFERENCES openemr_postcalendar_events(pc_eid),
    no_show_probability REAL,
    confidence_score REAL,
    risk_tier TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('AI', 'RULES')),
    model_version TEXT NOT NULL,
    status TEXT NOT NULL,
    overbook_suggested INTEGER NOT NULL DEFAULT 0,
    cold_start INTEGER NOT NULL DEFAULT 0,
    fallback_reason TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_model_audit_logs (           -- NEW
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL REFERENCES ai_appointment_predictions(prediction_id),
    reviewed_by_user INTEGER REFERENCES users(id),
    review_action TEXT NOT NULL,
    override_reason TEXT,
    corrected_tier TEXT,
    latency_ms REAL,
    circuit_breaker_state TEXT,
    execution_timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_patient_feedback (           -- NEW
    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pc_eid INTEGER NOT NULL UNIQUE REFERENCES openemr_postcalendar_events(pc_eid),
    actual_outcome TEXT NOT NULL CHECK (actual_outcome IN ('Arrived', 'No-Show', 'Cancelled')),
    retrain_eligible INTEGER NOT NULL DEFAULT 1
);
