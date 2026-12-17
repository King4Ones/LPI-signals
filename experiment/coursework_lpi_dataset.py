from __future__ import annotations

import csv
import importlib.util
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'BRSR-DataGen' / 'python' / 'brsr_datagen' / 'waveforms.py'
_spec = importlib.util.spec_from_file_location('brsr_waveforms', UPSTREAM)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f'Cannot load upstream waveform implementation: {UPSTREAM}')
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)

CLASSES = tuple(W.CLASS_NAMES)
SNR_LEVELS = tuple(range(-20, -9))
FS = 100e6
N_SAMPLES = 1024
N_CLEAN_PER_CLASS = 120
SEED = 20261205
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}


def is_costas(sequence: tuple[int, ...]) -> bool:
    """Check the distinct-displacement property for a Costas permutation."""
    for lag in range(1, len(sequence)):
        diffs = [sequence[i + lag] - sequence[i] for i in range(len(sequence) - lag)]
        if len(set(diffs)) != len(diffs):
            return False
    return True


def costas_arrays() -> dict[int, tuple[tuple[int, ...], ...]]:
    result = {}
    for n in (3, 4, 5):
        valid = [p for p in itertools.permutations(range(1, n + 1)) if is_costas(p)]
        if not valid:
            raise RuntimeError(f'No Costas arrays found for order {n}')
        result[n] = tuple(valid)
    return result


COSTAS = costas_arrays()


def sample_parameters(name: str, rng: np.random.Generator) -> dict[str, Any]:
    """Draw one parameter set from the BRSR-DataGen waveform ranges."""
    u = rng.uniform
    if name == 'LFM':
        return {'fc': float(u(FS / 6, FS / 5)), 'bandwidth': float(u(FS / 20, FS / 16)),
                'direction': str(rng.choice(['Down', 'Up']))}
    if name == 'Costas':
        order = int(rng.choice([3, 4, 5]))
        hops = COSTAS[order][int(rng.integers(len(COSTAS[order])))]
        return {'fcmin': float(u(FS / 30, FS / 24)), 'hops': list(hops), 'order': order}
    if name == 'BPSK':
        return {'fc': float(u(FS / 13, FS / 10)), 'barker_length': int(rng.choice([7, 11, 13])),
                'cycles_per_chip': 20}
    if name in ('Frank', 'P1', 'P2'):
        steps = [6, 8] if name == 'P2' else [6, 7, 8]
        return {'fc': float(u(FS / 6, FS / 5)), 'cycles_per_chip': int(rng.choice([3, 4, 5])),
                'steps': int(rng.choice(steps))}
    if name in ('P3', 'P4'):
        return {'fc': float(u(FS / 6, FS / 5)), 'cycles_per_chip': int(rng.choice([3, 4, 5])),
                'subcodes': int(rng.choice([36, 49, 64]))}
    if name in ('T1', 'T2'):
        return {'fc': float(u(FS / 6, FS / 5)), 'segments': int(rng.choice([4, 5, 6])),
                'phase_states': 2}
    if name in ('T3', 'T4'):
        return {'fc': float(u(FS / 13, FS / 10)), 'bandwidth': float(u(FS / 20, FS / 10)),
                'phase_states': 2}
    raise ValueError(f'Unknown waveform class {name}')


def make_waveform(name: str, p: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """Create a 1024-sample unit-power complex baseband waveform."""
    if name == 'LFM':
        x = W.type_LFM(N_SAMPLES, FS, 1.0, p['fc'], p['bandwidth'], p['direction'], rng, legacy=False)
    elif name == 'Costas':
        x = W.type_Costas(N_SAMPLES, FS, 1.0, p['fcmin'], p['hops'], rng)
    elif name == 'BPSK':
        x = W.type_Barker(p['cycles_per_chip'], FS, 1.0, p['fc'], p['barker_length'])
    elif name in ('Frank', 'P1', 'P2'):
        x = getattr(W, f'type_{name}')(p['cycles_per_chip'], FS, 1.0, p['fc'], p['steps'])
    elif name in ('P3', 'P4'):
        x = getattr(W, f'type_{name}')(p['cycles_per_chip'], FS, 1.0, p['fc'], p['subcodes'])
    elif name in ('T1', 'T2'):
        x = getattr(W, f'type_{name}')(FS, 1.0, p['fc'], p['phase_states'], p['segments'])
    else:
        x = getattr(W, f'type_{name}')(N_SAMPLES, FS, 1.0, p['fc'], p['phase_states'], p['bandwidth'])
    x = W.resample_linear(x, N_SAMPLES).astype(np.complex128, copy=False)
    # Random carrier phase and a mild gain nuisance, followed by unit-power normalization.
    x *= float(rng.uniform(0.8, 1.2)) * np.exp(1j * float(rng.uniform(-np.pi, np.pi)))
    power = float(np.mean(np.abs(x) ** 2))
    if not np.isfinite(power) or power <= 0:
        raise ValueError(f'Invalid signal power for class {name}')
    return x / np.sqrt(power)


def add_awgn_exact(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
    """Add circular complex AWGN and normalize its sample power to the requested SNR."""
    p_signal = float(np.mean(np.abs(x) ** 2))
    target_p_noise = p_signal / (10.0 ** (snr_db / 10.0))
    noise = (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)).astype(np.complex128)
    noise *= np.sqrt(target_p_noise / float(np.mean(np.abs(noise) ** 2)))
    y = x + noise
    measured = 10.0 * np.log10(p_signal / float(np.mean(np.abs(y - x) ** 2)))
    return y, noise, float(measured)


def main(out_dir: Path | None = None) -> None:
    out_dir = out_dir or (ROOT / 'experiment' / 'data')
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    split_names = ('train', 'validation', 'test')
    split_counts = (84, 18, 18)  # 70/15/15 of 120 clean realizations per class.

    records: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = {s: [] for s in split_names}
    clean_sources: list[tuple[str, int, str, str, np.ndarray]] = []
    for class_name in CLASSES:
        source_order = rng.permutation(N_CLEAN_PER_CLASS)
        train_ids = set(source_order[:split_counts[0]])
        validation_ids = set(source_order[split_counts[0]:split_counts[0] + split_counts[1]])
        for clean_ix in range(N_CLEAN_PER_CLASS):
            params = sample_parameters(class_name, rng)
            clean = make_waveform(class_name, params, rng)
            source_id = f'{class_name}_{clean_ix:04d}'
            if clean_ix in train_ids:
                split = 'train'
            elif clean_ix in validation_ids:
                split = 'validation'
            else:
                split = 'test'
            clean_sources.append((source_id, CLASS_TO_ID[class_name], class_name, split,
                                  np.stack((clean.real, clean.imag), axis=0).astype(np.float32)))
            for snr_db in SNR_LEVELS:
                noisy, noise, measured = add_awgn_exact(clean, snr_db, rng)
                row = {
                    'sample_id': f'{source_id}_snr{snr_db:+03d}',
                    'source_id': source_id,
                    'class_id': CLASS_TO_ID[class_name],
                    'class_name': class_name,
                    'snr_target_db': snr_db,
                    'snr_measured_db': measured,
                    'split': split,
                    'seed': SEED,
                    'parameters_json': json.dumps(params, sort_keys=True, separators=(',', ':')),
                }
                # Store I and Q as two real channels, preserving complex phase relationships.
                x_iq = np.stack((noisy.real, noisy.imag), axis=0).astype(np.float32)
                records[split].append((row, x_iq))

    all_meta = []
    for split in split_names:
        # Shuffle row order deterministically so that stored files do not group by class.
        permutation = rng.permutation(len(records[split]))
        records[split] = [records[split][i] for i in permutation]
        X = np.stack([item[1] for item in records[split]])
        meta = [item[0] for item in records[split]]
        y = np.asarray([r['class_id'] for r in meta], dtype=np.int64)
        snr = np.asarray([r['snr_target_db'] for r in meta], dtype=np.float32)
        ids = np.asarray([r['sample_id'] for r in meta], dtype='U64')
        sources = np.asarray([r['source_id'] for r in meta], dtype='U32')
        np.savez_compressed(out_dir / f'{split}.npz', x_iq=X, y=y, snr_db=snr,
                            sample_id=ids, source_id=sources, class_names=np.asarray(CLASSES))
        for row_no, row in enumerate(meta):
            row['row_no'] = row_no
            all_meta.append(row)

    clean_sources.sort(key=lambda item: item[0])
    np.savez_compressed(
        out_dir / 'clean_sources.npz',
        source_id=np.asarray([r[0] for r in clean_sources], dtype='U32'),
        class_id=np.asarray([r[1] for r in clean_sources], dtype=np.int64),
        class_name=np.asarray([r[2] for r in clean_sources], dtype='U16'),
        split=np.asarray([r[3] for r in clean_sources], dtype='U16'),
        x_clean_iq=np.stack([r[4] for r in clean_sources]),
        class_names=np.asarray(CLASSES),
    )

    with (out_dir / 'manifest.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_meta[0].keys()))
        writer.writeheader()
        writer.writerows(all_meta)

    config = {
        'generator': 'coursework_lpi_dataset.py',
        'upstream_waveform_source': 'BRSR-DataGen/python/brsr_datagen/waveforms.py',
        'upstream_license': 'MIT',
        'seed': SEED,
        'classes': list(CLASSES),
        'class_note': 'BPSK uses Barker phase codes in the upstream waveform implementation.',
        'snr_levels_db': list(SNR_LEVELS),
        'clean_realizations_per_class': N_CLEAN_PER_CLASS,
        'split_realizations_per_class': dict(zip(split_names, split_counts)),
        'samples_per_class_per_snr': dict(zip(split_names, split_counts)),
        'signal_samples': N_SAMPLES,
        'sampling_rate_hz': FS,
        'channel': 'unit-power complex baseband with circular complex AWGN only',
        'snr_convention': 'measured from clean signal power divided by added noise power; noise is normalized to exact sample SNR',
        'costas_note': 'valid Costas arrays enumerated and selected for orders 3, 4, and 5',
        'lfm_note': 'unit-amplitude phase convention (legacy amplitude bug disabled)',
        'split_note': 'all SNR variants of each clean source_id remain in exactly one split',
        'storage': 'one compressed NumPy NPZ per split, clean_sources.npz, and manifest.csv',
    }
    (out_dir / 'generation_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(json.dumps({s: len(records[s]) for s in split_names}, ensure_ascii=False))
    print(f'Wrote dataset to {out_dir}')


if __name__ == '__main__':
    main()
