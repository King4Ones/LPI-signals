from __future__ import annotations
import csv, json, sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
DB = RESULTS / 'warehouse.sqlite'

CLASS_INFO = {
    'LFM': ('frequency_modulated', 'Linear frequency-modulated pulse'),
    'Costas': ('frequency_hopping', 'Pulse with a valid Costas frequency-hop sequence'),
    'BPSK': ('binary_phase_code', 'Barker-coded binary phase-shift keying'),
    'Frank': ('polyphase_code', 'Frank polyphase pulse-compression code'),
    'P1': ('polyphase_code', 'P1 polyphase pulse-compression code'),
    'P2': ('polyphase_code', 'P2 polyphase pulse-compression code'),
    'P3': ('polyphase_code', 'P3 polyphase pulse-compression code'),
    'P4': ('polyphase_code', 'P4 polyphase pulse-compression code'),
    'T1': ('polytime_code', 'T1 polytime phase-coded waveform'),
    'T2': ('polytime_code', 'T2 polytime phase-coded waveform'),
    'T3': ('polytime_code', 'T3 polytime phase-coded waveform'),
    'T4': ('polytime_code', 'T4 polytime phase-coded waveform'),
}
MODEL_INFO = {
    'real_cnn': ('1.0', 'real_valued_CNN', 'global_average', 0, 'Real-valued 1D CNN control model.'),
    'complex_cnn': ('1.0', 'complex_valued_CNN', 'global_average_magnitude', 0, 'Complex convolution with first-order mean and magnitude pooling.'),
    'complex_hso': ('1.0', 'complex_valued_CNN', 'Hermitian_second_order', 0, 'Complex CNN with Hermitian covariance pooling.'),
    'hybrid_snr': ('1.0', 'complex_valued_CNN', 'Hermitian_second_order', 1, 'Complex CNN with Hermitian pooling and a self-estimated SNR-conditioned classifier.'),
}

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def snr_band(snr):
    return '−20…−16 dB' if snr <= -16 else '−15…−10 dB'

def main():
    runs = read_csv(RESULTS / 'runs.csv')
    predictions = read_csv(RESULTS / 'predictions.csv')
    metrics = read_csv(RESULTS / 'metrics.csv')
    manifest = read_csv(DATA / 'manifest.csv')
    config = json.loads((DATA / 'generation_config.json').read_text(encoding='utf-8'))
    run_config = json.loads((RESULTS / 'run_config.json').read_text(encoding='utf-8'))
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.execute('PRAGMA foreign_keys=ON')
    con.executescript((ROOT / 'schema.sql').read_text(encoding='utf-8'))
    con.execute('''INSERT INTO dim_dataset
        (dataset_id,dataset_name,generator,generator_version,seed,signal_length,sample_rate_hz,
         snr_min_db,snr_max_db,channel_description,source_reference)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
        ('lpi_iq_synth_v1','Synthetic LPI IQ classification set',config['generator'],'1.0',
         int(config['seed']),int(config['signal_samples']),float(config['sampling_rate_hz']),
         min(config['snr_levels_db']),max(config['snr_levels_db']),config['channel'],
         'BRSR-DataGen waveform implementation, adapted for AWGN-only LPI classification; MIT license'))
    dataset_key = con.execute('SELECT dataset_key FROM dim_dataset').fetchone()[0]

    classes = config['classes']
    for key, name in enumerate(classes, 1):
        family, desc = CLASS_INFO[name]
        con.execute('INSERT INTO dim_signal_class VALUES (?,?,?,?)',(key,name,family,desc))
    class_key = {name:i+1 for i,name in enumerate(classes)}
    for key, snr in enumerate(config['snr_levels_db'], 1):
        con.execute('INSERT INTO dim_snr VALUES (?,?,?)',(key,float(snr),snr_band(float(snr))))
    snr_key = {float(snr):i+1 for i,snr in enumerate(config['snr_levels_db'])}
    split_info = {'train':'Fit model parameters.','validation':'Select best epoch using validation loss.','test':'Final holdout evaluation.'}
    for key,(name,purpose) in enumerate(split_info.items(),1):
        con.execute('INSERT INTO dim_split VALUES (?,?,?)',(key,name,purpose))
    split_key = {name:i+1 for i,name in enumerate(split_info)}
    for key,(name,(version,family,pooling,snr_aware,desc)) in enumerate(MODEL_INFO.items(),1):
        con.execute('INSERT INTO dim_model VALUES (?,?,?,?,?,?,?)',(key,name,version,family,pooling,snr_aware,desc))
    model_key = {name:i+1 for i,name in enumerate(MODEL_INFO)}

    created = datetime.now(timezone.utc).isoformat(timespec='seconds')
    run_key = {}
    for r in runs:
        name = r['model']
        run_id = f"{name}_seed{r['seed']}"
        con.execute('''INSERT INTO dim_experiment_run
            (run_id,model_key,dataset_key,run_timestamp,random_seed,requested_epochs,best_epoch,
             batch_size,learning_rate,training_seconds,parameter_count,input_scale,inference_ms_per_sample,
             snr_estimation_accuracy,snr_estimation_mae_db)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (run_id,model_key[name],dataset_key,created,int(r['seed']),int(r['epochs_requested']),
             int(r['best_epoch']),int(run_config['batch_size']),0.001,float(r['training_seconds']),
             int(r['parameter_count']),float(r['input_scale']),float(r['inference_ms_per_sample']),
             float(r['snr_estimation_accuracy']) if r.get('snr_estimation_accuracy') else None,
             float(r['snr_estimation_mae_db']) if r.get('snr_estimation_mae_db') else None))
        run_key[name] = con.execute('SELECT run_key FROM dim_experiment_run WHERE run_id=?',(run_id,)).fetchone()[0]

    con.executemany('''INSERT INTO fact_signal
        (sample_id,source_id,dataset_key,class_key,snr_key,split_key,file_name,row_no,snr_measured_db,seed)
        VALUES (?,?,?,?,?,?,?,?,?,?)''',[
        (r['sample_id'],r['source_id'],dataset_key,class_key[r['class_name']],snr_key[float(r['snr_target_db'])],
         split_key[r['split']],f"data/{r['split']}.npz",int(r['row_no']),float(r['snr_measured_db']),int(r['seed']))
        for r in manifest])
    con.executemany('''INSERT INTO fact_prediction
        (run_key,sample_id,true_class_key,predicted_class_key,confidence,predicted_snr_db,snr_abs_error_db,is_correct,inference_ms)
        VALUES (?,?,?,?,?,?,?,?,?)''',[
        (run_key[r['model']],r['sample_id'],class_key[r['true_class']],class_key[r['predicted_class']],
         float(r['confidence']),float(r['predicted_snr_db']) if r.get('predicted_snr_db') else None,
         float(r['snr_abs_error_db']) if r.get('snr_abs_error_db') else None,
         int(r['is_correct']),float(r['inference_ms'])) for r in predictions])
    con.executemany('''INSERT INTO fact_class_snr_metric
        (run_key,class_key,snr_key,sample_count,accuracy,precision,recall,f1)
        VALUES (?,?,?,?,?,?,?,?)''',[
        (run_key[r['model']],class_key[r['class_name']],snr_key[float(r['snr_db'])],int(r['n_samples']),
         float(r['accuracy']),float(r['precision_macro']),float(r['recall_macro']),float(r['f1_macro']))
        for r in metrics if r['class_name'] != 'ALL'])
    con.commit()
    counts = {table:con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
              for table in ('fact_signal','fact_prediction','fact_class_snr_metric')}
    fk_errors = con.execute('PRAGMA foreign_key_check').fetchall()
    model_snr_rows = con.execute('SELECT COUNT(*) FROM v_metrics_by_model_snr').fetchone()[0]
    assert counts['fact_signal'] == len(manifest)
    assert counts['fact_prediction'] == len(predictions)
    assert counts['fact_class_snr_metric'] == len([r for r in metrics if r['class_name'] != 'ALL'])
    assert not fk_errors
    assert model_snr_rows == len(runs) * len(config['snr_levels_db'])
    summary = con.execute('''SELECT model_name,snr_db,ROUND(accuracy,4),ROUND(macro_f1,4)
                             FROM v_metrics_by_model_snr ORDER BY model_name,snr_db''').fetchall()
    (RESULTS/'warehouse_summary.json').write_text(json.dumps({'row_counts':counts,'foreign_key_check':'pass',
        'metrics_by_model_snr':summary},indent=2),encoding='utf-8')
    con.close()
    print(json.dumps({'row_counts':counts,'foreign_key_errors':fk_errors,'model_snr_rows':model_snr_rows},indent=2))
    print(f'Built {DB}')

if __name__ == '__main__':
    main()
