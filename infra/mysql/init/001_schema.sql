-- TRBC Maternity Demo — seeded empty deliveries schema
-- Scaffold only: structure mirrors the shape of production clinical data.
-- No rows are inserted here; /pipeline populates via the DataSource interface.

CREATE TABLE IF NOT EXISTS deliveries (
    id                    BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    patient_ref           VARCHAR(64)     NOT NULL,
    maternal_age          TINYINT UNSIGNED,
    gestational_age_weeks DECIMAL(4,1),
    parity                TINYINT UNSIGNED,
    bmi                   DECIMAL(5,2),
    ethnicity             VARCHAR(64),
    deprivation_decile    TINYINT UNSIGNED,
    prior_c_section       BOOLEAN,
    hypertension          BOOLEAN,
    diabetes              BOOLEAN,
    systolic_bp           SMALLINT UNSIGNED,
    diastolic_bp          SMALLINT UNSIGNED,
    booking_delay_weeks   DECIMAL(4,1),
    outcome               VARCHAR(64),
    created_at            TIMESTAMP       DEFAULT CURRENT_TIMESTAMP,
    updated_at            TIMESTAMP       DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE INDEX idx_deliveries_patient_ref ON deliveries (patient_ref);
