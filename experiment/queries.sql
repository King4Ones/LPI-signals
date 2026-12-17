-- Roll-up: compare macro-F1 and accuracy by model and SNR band.
SELECT model_name, snr_band,
       ROUND(AVG(macro_f1), 4) AS mean_macro_f1,
       ROUND(AVG(accuracy), 4) AS mean_accuracy
FROM v_metrics_by_model_snr
GROUP BY model_name, snr_band
ORDER BY model_name, snr_band;

-- Drill-down: detailed performance for every waveform class at each SNR.
SELECT m.model_name, s.snr_db, c.class_name,
       f.sample_count, ROUND(f.accuracy, 4) AS accuracy,
       ROUND(f.f1, 4) AS f1
FROM fact_class_snr_metric f
JOIN dim_experiment_run r ON r.run_key = f.run_key
JOIN dim_model m ON m.model_key = r.model_key
JOIN dim_signal_class c ON c.class_key = f.class_key
JOIN dim_snr s ON s.snr_key = f.snr_key
ORDER BY m.model_name, s.snr_db, c.class_name;

-- Slice: confusion counts for one model at the lowest tested SNR.
SELECT true_class, predicted_class, sample_count
FROM v_confusion_counts
WHERE model_name = 'hybrid_snr' AND snr_db = -20
ORDER BY true_class, predicted_class;

-- Compare the estimated SNR with the generator's known test label.
SELECT m.model_name,
       ROUND(AVG(p.snr_abs_error_db), 3) AS mean_absolute_snr_error_db,
       ROUND(AVG(CASE WHEN p.is_correct = 1 THEN 1.0 ELSE 0.0 END), 4) AS classification_accuracy
FROM fact_prediction p
JOIN dim_experiment_run r ON r.run_key = p.run_key
JOIN dim_model m ON m.model_key = r.model_key
WHERE p.snr_abs_error_db IS NOT NULL
GROUP BY m.model_name;

-- Data quality: signal counts by split, class and SNR.
SELECT sp.split_name, c.class_name, s.snr_db, COUNT(*) AS sample_count
FROM fact_signal f
JOIN dim_split sp ON sp.split_key = f.split_key
JOIN dim_signal_class c ON c.class_key = f.class_key
JOIN dim_snr s ON s.snr_key = f.snr_key
GROUP BY sp.split_name, c.class_name, s.snr_db
ORDER BY sp.split_name, c.class_name, s.snr_db;
