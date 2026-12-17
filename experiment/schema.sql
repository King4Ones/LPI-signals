PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dim_dataset (
    dataset_key INTEGER PRIMARY KEY,
    dataset_id TEXT NOT NULL UNIQUE,
    dataset_name TEXT NOT NULL,
    generator TEXT NOT NULL,
    generator_version TEXT NOT NULL,
    seed INTEGER NOT NULL,
    signal_length INTEGER NOT NULL,
    sample_rate_hz REAL NOT NULL,
    snr_min_db REAL NOT NULL,
    snr_max_db REAL NOT NULL,
    channel_description TEXT NOT NULL,
    source_reference TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_signal_class (
    class_key INTEGER PRIMARY KEY,
    class_name TEXT NOT NULL UNIQUE,
    waveform_family TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_snr (
    snr_key INTEGER PRIMARY KEY,
    snr_db REAL NOT NULL UNIQUE,
    snr_band TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_split (
    split_key INTEGER PRIMARY KEY,
    split_name TEXT NOT NULL UNIQUE,
    purpose TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_model (
    model_key INTEGER PRIMARY KEY,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_family TEXT NOT NULL,
    pooling_method TEXT NOT NULL,
    snr_aware INTEGER NOT NULL CHECK (snr_aware IN (0, 1)),
    description TEXT NOT NULL,
    UNIQUE (model_name, model_version)
);

CREATE TABLE IF NOT EXISTS dim_experiment_run (
    run_key INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE,
    model_key INTEGER NOT NULL REFERENCES dim_model(model_key),
    dataset_key INTEGER NOT NULL REFERENCES dim_dataset(dataset_key),
    run_timestamp TEXT NOT NULL,
    random_seed INTEGER NOT NULL,
    requested_epochs INTEGER NOT NULL,
    best_epoch INTEGER NOT NULL,
    batch_size INTEGER NOT NULL,
    learning_rate REAL NOT NULL,
    training_seconds REAL NOT NULL,
    parameter_count INTEGER NOT NULL,
    input_scale REAL NOT NULL,
    inference_ms_per_sample REAL NOT NULL,
    snr_estimation_accuracy REAL,
    snr_estimation_mae_db REAL
);

-- Grain: one generated noisy IQ sample at one SNR, class and split.
CREATE TABLE IF NOT EXISTS fact_signal (
    sample_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    dataset_key INTEGER NOT NULL REFERENCES dim_dataset(dataset_key),
    class_key INTEGER NOT NULL REFERENCES dim_signal_class(class_key),
    snr_key INTEGER NOT NULL REFERENCES dim_snr(snr_key),
    split_key INTEGER NOT NULL REFERENCES dim_split(split_key),
    file_name TEXT NOT NULL,
    row_no INTEGER NOT NULL,
    snr_measured_db REAL NOT NULL,
    seed INTEGER NOT NULL,
    UNIQUE (file_name, row_no)
);

-- Grain: one model prediction for one test signal in one experiment run.
CREATE TABLE IF NOT EXISTS fact_prediction (
    run_key INTEGER NOT NULL REFERENCES dim_experiment_run(run_key),
    sample_id TEXT NOT NULL REFERENCES fact_signal(sample_id),
    true_class_key INTEGER NOT NULL REFERENCES dim_signal_class(class_key),
    predicted_class_key INTEGER NOT NULL REFERENCES dim_signal_class(class_key),
    confidence REAL NOT NULL,
    predicted_snr_db REAL,
    snr_abs_error_db REAL,
    is_correct INTEGER NOT NULL CHECK (is_correct IN (0, 1)),
    inference_ms REAL NOT NULL,
    PRIMARY KEY (run_key, sample_id)
);

-- Grain: one experiment run × true class × SNR.
CREATE TABLE IF NOT EXISTS fact_class_snr_metric (
    run_key INTEGER NOT NULL REFERENCES dim_experiment_run(run_key),
    class_key INTEGER NOT NULL REFERENCES dim_signal_class(class_key),
    snr_key INTEGER NOT NULL REFERENCES dim_snr(snr_key),
    sample_count INTEGER NOT NULL,
    accuracy REAL NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    f1 REAL NOT NULL,
    PRIMARY KEY (run_key, class_key, snr_key)
);

CREATE INDEX IF NOT EXISTS ix_signal_class_snr ON fact_signal(class_key, snr_key, split_key);
CREATE INDEX IF NOT EXISTS ix_prediction_sample ON fact_prediction(sample_id);
CREATE INDEX IF NOT EXISTS ix_metric_snr_run ON fact_class_snr_metric(snr_key, run_key);

CREATE VIEW IF NOT EXISTS v_metrics_by_model_snr AS
SELECT r.run_id, m.model_name, s.snr_db, s.snr_band,
       SUM(f.sample_count) AS sample_count,
       AVG(f.f1) AS macro_f1,
       SUM(f.accuracy * f.sample_count) / SUM(f.sample_count) AS accuracy,
       AVG(f.precision) AS macro_precision,
       AVG(f.recall) AS macro_recall
FROM fact_class_snr_metric f
JOIN dim_experiment_run r ON r.run_key = f.run_key
JOIN dim_model m ON m.model_key = r.model_key
JOIN dim_snr s ON s.snr_key = f.snr_key
GROUP BY r.run_id, m.model_name, s.snr_db, s.snr_band;

CREATE VIEW IF NOT EXISTS v_confusion_counts AS
SELECT r.run_id, m.model_name, s.snr_db,
       tc.class_name AS true_class, pc.class_name AS predicted_class,
       COUNT(*) AS sample_count
FROM fact_prediction p
JOIN dim_experiment_run r ON r.run_key = p.run_key
JOIN dim_model m ON m.model_key = r.model_key
JOIN fact_signal sig ON sig.sample_id = p.sample_id
JOIN dim_snr s ON s.snr_key = sig.snr_key
JOIN dim_signal_class tc ON tc.class_key = p.true_class_key
JOIN dim_signal_class pc ON pc.class_key = p.predicted_class_key
GROUP BY r.run_id, m.model_name, s.snr_db, tc.class_name, pc.class_name;

CREATE VIEW IF NOT EXISTS v_run_summary AS
SELECT r.run_id, m.model_name, r.random_seed, r.best_epoch,
       r.training_seconds, r.parameter_count, r.inference_ms_per_sample,
       AVG(f.f1) AS macro_f1_over_all_class_snr,
       SUM(f.accuracy * f.sample_count) / SUM(f.sample_count) AS accuracy_over_all_class_snr
FROM dim_experiment_run r
JOIN dim_model m ON m.model_key = r.model_key
JOIN fact_class_snr_metric f ON f.run_key = r.run_key
GROUP BY r.run_key, m.model_name;
