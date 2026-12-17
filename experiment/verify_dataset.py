from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'data'
EXPECTED_SNR = tuple(range(-20, -9))
EXPECTED_SPLIT_SOURCES = {'train': 84, 'validation': 18, 'test': 18}
TOLERANCE_DB = 0.02


def is_costas(sequence: tuple[int, ...]) -> bool:
    for lag in range(1, len(sequence)):
        diffs = [sequence[i + lag] - sequence[i] for i in range(len(sequence) - lag)]
        if len(set(diffs)) != len(diffs):
            return False
    return True


def main() -> None:
    cfg = json.loads((DATA / 'generation_config.json').read_text(encoding='utf-8'))
    classes = cfg['classes']
    with (DATA / 'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))

    source_split: dict[str, str] = {}
    counts = Counter()
    source_class_counts = Counter()
    for r in rows:
        key = (r['split'], r['class_name'], int(r['snr_target_db']))
        counts[key] += 1
        source_class_counts[(r['split'], r['class_name'], r['source_id'])] += 1
        old = source_split.setdefault(r['source_id'], r['split'])
        assert old == r['split'], f"Source ID {r['source_id']} crosses splits"
    assert set(int(r['snr_target_db']) for r in rows) == set(EXPECTED_SNR)

    split_report = {}
    for split, n_sources in EXPECTED_SPLIT_SOURCES.items():
        for class_name in classes:
            assert len({r['source_id'] for r in rows if r['split'] == split and r['class_name'] == class_name}) == n_sources
            for snr in EXPECTED_SNR:
                assert counts[(split, class_name, snr)] == n_sources, (split, class_name, snr, counts[(split, class_name, snr)])

    source_archive = np.load(DATA / 'clean_sources.npz', allow_pickle=False)
    clean_by_id = {sid: signal for sid, signal in zip(source_archive['source_id'].tolist(), source_archive['x_clean_iq'])}
    assert len(clean_by_id) == len(source_archive['source_id']) == len(classes) * sum(EXPECTED_SPLIT_SOURCES.values())
    assert source_archive['x_clean_iq'].shape[1:] == (2, 1024)
    for split in EXPECTED_SPLIT_SOURCES:
        split_rows = sorted((r for r in rows if r['split'] == split), key=lambda r: int(r['row_no']))
        archive = np.load(DATA / f'{split}.npz', allow_pickle=False)
        x = archive['x_iq']
        assert x.shape == (len(split_rows), 2, 1024), (split, x.shape, len(split_rows))
        assert np.isfinite(x).all()
        assert np.array_equal(archive['y'], np.asarray([int(r['class_id']) for r in split_rows]))
        assert np.array_equal(archive['snr_db'], np.asarray([float(r['snr_target_db']) for r in split_rows], dtype=np.float32))
        assert np.array_equal(archive['sample_id'].astype(str), np.asarray([r['sample_id'] for r in split_rows]))
        max_error = 0.0
        for r, iq in zip(split_rows, x):
            clean_iq = clean_by_id[r['source_id']]
            noisy = iq[0].astype(np.float64) + 1j * iq[1].astype(np.float64)
            clean = clean_iq[0].astype(np.float64) + 1j * clean_iq[1].astype(np.float64)
            measured = 10 * np.log10(np.mean(np.abs(clean) ** 2) / np.mean(np.abs(noisy - clean) ** 2))
            error = abs(measured - float(r['snr_target_db']))
            max_error = max(max_error, error)
            assert error <= TOLERANCE_DB, (r['sample_id'], measured, r['snr_target_db'])
            params = json.loads(r['parameters_json'])
            if r['class_name'] == 'Costas':
                assert is_costas(tuple(params['hops'])), (r['sample_id'], params['hops'])
        print(f'{split}: {len(split_rows)} samples, {max_error:.6f} dB max SNR error')
        split_report[split] = {
            'samples': len(split_rows),
            'classes': len(set(r['class_name'] for r in split_rows)),
            'snr_levels': len(set(float(r['snr_target_db']) for r in split_rows)),
            'max_snr_error_db': max_error,
            'shape': list(x.shape),
        }

    assert len(rows) == sum(EXPECTED_SPLIT_SOURCES.values()) * len(classes) * len(EXPECTED_SNR)
    print(f"verified {len(rows)} samples; {len(classes)} classes; SNR {min(EXPECTED_SNR)}..{max(EXPECTED_SNR)} dB")
    print('class/SNR balance, source-group split, waveform integrity and measured SNR: PASS')
    (DATA / 'verification_report.json').write_text(json.dumps({
        'status': 'PASS', 'total_samples': len(rows), 'classes': len(classes),
        'snr_levels_db': list(EXPECTED_SNR), 'split_sources_per_class': EXPECTED_SPLIT_SOURCES,
        'source_overlap_across_splits': False, 'all_finite': True,
        'checks': ['class/SNR balance', 'source-group split', 'array shape and labels',
                   'finite values', 'measured SNR within 0.02 dB', 'Costas displacement property'],
        'splits': split_report,
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
