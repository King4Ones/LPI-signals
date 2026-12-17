from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
RESULTS_DIR = ROOT / 'results'
CLASS_NAMES = [
    'LFM', 'Costas', 'BPSK', 'Frank', 'P1', 'P2', 'P3', 'P4', 'T1', 'T2', 'T3', 'T4'
]


class ComplexConv1d(nn.Module):
    """Complex convolution implemented with the exact real/imaginary product rule."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0):
        super().__init__()
        self.wr = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        self.wi = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        self.br = nn.Parameter(torch.zeros(out_channels))
        self.bi = nn.Parameter(torch.zeros(out_channels))
        self.padding = padding
        scale = (1.0 / (in_channels * kernel_size)) ** 0.5
        nn.init.normal_(self.wr, mean=0.0, std=scale / 2**0.5)
        nn.init.normal_(self.wi, mean=0.0, std=scale / 2**0.5)

    def forward(self, xr: torch.Tensor, xi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rr = F.conv1d(xr, self.wr, padding=self.padding)
        ii = F.conv1d(xi, self.wi, padding=self.padding)
        ri = F.conv1d(xr, self.wi, padding=self.padding)
        ir = F.conv1d(xi, self.wr, padding=self.padding)
        return rr - ii + self.br[None, :, None], ri + ir + self.bi[None, :, None]


class ModReLU(nn.Module):
    """Magnitude-gated complex activation that keeps the input phase."""
    def __init__(self, channels: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, xr: torch.Tensor, xi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mag = torch.sqrt(xr.square() + xi.square() + 1e-8)
        scale = F.relu(mag + self.bias) / mag
        return xr * scale, xi * scale


class ComplexCNN(nn.Module):
    def __init__(self, pooling: str = 'avg', snr_aware: bool = False, classes: int = 12):
        super().__init__()
        self.pooling = pooling
        self.snr_aware = snr_aware
        self.conv1 = ComplexConv1d(1, 8, 7, padding=3)
        self.act1 = ModReLU(8)
        self.conv2 = ComplexConv1d(8, 16, 7, padding=3)
        self.act2 = ModReLU(16)
        self.conv3 = ComplexConv1d(16, 24, 7, padding=3)
        self.act3 = ModReLU(24)
        descriptor_size = 24 * 24 if pooling == 'hermitian_second_order' else 72
        self.snr_head = (nn.Sequential(nn.Linear(descriptor_size, 32), nn.GELU(), nn.Linear(32, 11))
                         if snr_aware else None)
        self.head = nn.Sequential(nn.Linear(descriptor_size + (11 if snr_aware else 0), 64),
                                  nn.GELU(), nn.Linear(64, classes))

    @staticmethod
    def _complex_avg_pool(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool1d(x, kernel_size=2, stride=2)

    @staticmethod
    def _hermitian_covariance_descriptor(xr: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        z = torch.complex(xr, xi)
        z = z - z.mean(dim=-1, keepdim=True)
        cov = torch.matmul(z, z.conj().transpose(-1, -2)) / max(z.shape[-1] - 1, 1)
        diag = torch.diagonal(cov, dim1=-2, dim2=-1).real
        upper = torch.triu_indices(cov.shape[-2], cov.shape[-1], offset=1, device=cov.device)
        offdiag = cov[:, upper[0], upper[1]]
        # A Hermitian C×C matrix contains C real diagonal and C(C−1)/2 complex upper entries.
        return torch.cat((diag, offdiag.real, offdiag.imag), dim=1)

    def forward(self, x: torch.Tensor, snr_db: torch.Tensor | None = None) -> torch.Tensor:
        xr, xi = x[:, 0:1], x[:, 1:2]
        xr, xi = self.conv1(xr, xi)
        xr, xi = self.act1(xr, xi)
        xr, xi = self._complex_avg_pool(xr), self._complex_avg_pool(xi)
        xr, xi = self.conv2(xr, xi)
        xr, xi = self.act2(xr, xi)
        xr, xi = self._complex_avg_pool(xr), self._complex_avg_pool(xi)
        xr, xi = self.conv3(xr, xi)
        xr, xi = self.act3(xr, xi)
        if self.pooling == 'hermitian_second_order':
            descriptor = self._hermitian_covariance_descriptor(xr, xi)
        else:
            magnitude = torch.sqrt(xr.square() + xi.square() + 1e-8)
            descriptor = torch.cat((xr.mean(dim=-1), xi.mean(dim=-1), magnitude.mean(dim=-1)), dim=1)
        if self.snr_aware:
            snr_logits = self.snr_head(descriptor)
            snr_probabilities = torch.softmax(snr_logits, dim=1)
            class_logits = self.head(torch.cat((descriptor, snr_probabilities), dim=1))
            return class_logits, snr_logits
        return self.head(descriptor)


class RealCNN(nn.Module):
    def __init__(self, classes: int = 12):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 8, 7, padding=3), nn.BatchNorm1d(8), nn.GELU(), nn.AvgPool1d(2),
            nn.Conv1d(8, 16, 7, padding=3), nn.BatchNorm1d(16), nn.GELU(), nn.AvgPool1d(2),
            nn.Conv1d(16, 24, 7, padding=3), nn.BatchNorm1d(24), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(24, 64), nn.GELU(), nn.Linear(64, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).mean(dim=-1))


def load_split(name: str, scale: float) -> TensorDataset:
    data = np.load(DATA_DIR / f'{name}.npz', allow_pickle=False)
    x = torch.from_numpy(data['x_iq'].astype(np.float32) / scale)
    y = torch.from_numpy(data['y'].astype(np.int64))
    snr = torch.from_numpy(data['snr_db'].astype(np.float32))
    return TensorDataset(x, y, snr)


def model_factory(name: str) -> nn.Module:
    if name == 'real_cnn':
        return RealCNN()
    if name == 'complex_cnn':
        return ComplexCNN(pooling='avg')
    if name == 'complex_hso':
        return ComplexCNN(pooling='hermitian_second_order')
    if name == 'hybrid_snr':
        return ComplexCNN(pooling='hermitian_second_order', snr_aware=True)
    raise ValueError(name)


def metric_row(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, snr_db: float | None) -> dict:
    counts = np.bincount(y_true, minlength=len(CLASS_NAMES))
    _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)), zero_division=0)
    return {
        'model': model_name,
        'snr_db': 'ALL' if snr_db is None else snr_db,
        'class_name': 'ALL',
        'n_samples': int(len(y_true)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision_macro': float(precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)[0]),
        'recall_macro': float(precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)[1]),
        'f1_macro': float(np.mean(f1)),
    }


def run_one(model_name: str, seed: int, epochs: int, batch_size: int, patience: int) -> tuple[list[dict], list[dict], dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    raw = np.load(DATA_DIR / 'train.npz', allow_pickle=False)['x_iq']
    scale = float(np.sqrt(np.mean(np.square(raw.astype(np.float64)))))
    train_ds = load_split('train', scale)
    val_ds = load_split('validation', scale)
    test_raw = np.load(DATA_DIR / 'test.npz', allow_pickle=False)
    test_ds = load_split('test', scale)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = model_factory(model_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_loss = float('inf')
    best_state = None
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y, snr in train_dl:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x)
            if model_name == 'hybrid_snr':
                logits, snr_logits = outputs
                snr_label = torch.round(snr + 20.0).long().clamp(0, 10)
                loss = F.cross_entropy(logits, y) + 0.25 * F.cross_entropy(snr_logits, snr_label)
            else:
                logits = outputs
                loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
        model.eval()
        total_loss, total = 0.0, 0
        with torch.inference_mode():
            for x, y, snr in val_dl:
                outputs = model(x)
                logits = outputs[0] if model_name == 'hybrid_snr' else outputs
                total_loss += float(F.cross_entropy(logits, y, reduction='sum'))
                total += len(y)
        val_loss = total_loss / total
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    train_seconds = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)

    y_true_parts, y_pred_parts, conf_parts, lat_parts, snr_pred_parts, snr_bin_parts = [], [], [], [], [], []
    model.eval()
    with torch.inference_mode():
        for x, y, snr in test_dl:
            t0 = time.perf_counter()
            outputs = model(x)
            logits = outputs[0] if model_name == 'hybrid_snr' else outputs
            elapsed = time.perf_counter() - t0
            probs = torch.softmax(logits, dim=1)
            confidence, pred = probs.max(dim=1)
            y_true_parts.append(y.numpy())
            y_pred_parts.append(pred.numpy())
            conf_parts.append(confidence.numpy())
            lat_parts.extend([elapsed * 1000 / len(y)] * len(y))
            if model_name == 'hybrid_snr':
                snr_prob = torch.softmax(outputs[1], dim=1)
                snr_values = torch.arange(-20, -9, dtype=snr_prob.dtype)
                snr_pred_parts.append((snr_prob * snr_values[None, :]).sum(dim=1).numpy())
                snr_bin_parts.append((torch.argmax(snr_prob, dim=1) - 20).numpy())
    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)
    confidence = np.concatenate(conf_parts)
    latency_ms = float(np.mean(lat_parts))
    snrs = test_raw['snr_db'].astype(np.float32)
    sample_ids = test_raw['sample_id'].astype(str)
    source_ids = test_raw['source_id'].astype(str)
    predicted_snrs = np.concatenate(snr_pred_parts) if snr_pred_parts else np.full(len(snrs), np.nan)
    predicted_snr_bins = np.concatenate(snr_bin_parts) if snr_bin_parts else np.full(len(snrs), np.nan)
    snr_estimation_accuracy = (float(np.mean(predicted_snr_bins == snrs))
                               if snr_pred_parts else None)
    snr_estimation_mae_db = (float(np.mean(np.abs(predicted_snrs - snrs)))
                             if snr_pred_parts else None)

    metrics = [metric_row(model_name, y_true, y_pred, None)]
    for snr_value in sorted(np.unique(snrs)):
        mask = snrs == snr_value
        metrics.append(metric_row(model_name, y_true[mask], y_pred[mask], float(snr_value)))
        for class_id, class_name in enumerate(CLASS_NAMES):
            cmask = mask & (y_true == class_id)
            prec, rec, f1, _ = precision_recall_fscore_support(
                y_true[mask], y_pred[mask], labels=[class_id], average='macro', zero_division=0)
            metrics.append({
                'model': model_name, 'snr_db': float(snr_value), 'class_name': class_name,
                'n_samples': int(cmask.sum()), 'accuracy': float(np.mean(y_pred[cmask] == class_id)),
                'precision_macro': float(prec), 'recall_macro': float(rec), 'f1_macro': float(f1),
            })
    predictions = []
    for i in range(len(y_true)):
        predictions.append({
            'model': model_name, 'seed': seed, 'sample_id': sample_ids[i], 'source_id': source_ids[i],
            'true_class': CLASS_NAMES[int(y_true[i])], 'predicted_class': CLASS_NAMES[int(y_pred[i])],
            'snr_db': float(snrs[i]), 'confidence': float(confidence[i]),
            'predicted_snr_db': None if np.isnan(predicted_snrs[i]) else float(predicted_snrs[i]),
            'snr_abs_error_db': None if np.isnan(predicted_snrs[i]) else float(abs(predicted_snrs[i] - snrs[i])),
            'is_correct': int(y_true[i] == y_pred[i]), 'inference_ms': latency_ms,
        })
    run = {
        'model': model_name, 'seed': seed, 'best_epoch': best_epoch, 'epochs_requested': epochs,
        'validation_loss': best_loss, 'training_seconds': train_seconds, 'inference_ms_per_sample': latency_ms,
        'parameter_count': sum(p.numel() for p in model.parameters()), 'input_scale': scale,
        'accuracy_overall': float(accuracy_score(y_true, y_pred)),
        'f1_macro_overall': metric_row(model_name, y_true, y_pred, None)['f1_macro'],
        'snr_estimation_accuracy': snr_estimation_accuracy,
        'snr_estimation_mae_db': snr_estimation_mae_db,
    }
    return metrics, predictions, run


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=['real_cnn', 'complex_cnn', 'complex_hso', 'hybrid_snr'])
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--outdir', type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    all_metrics, all_predictions, all_runs = [], [], []
    for name in args.models:
        print(f'Training {name} (seed {args.seed})...', flush=True)
        metrics, predictions, run = run_one(name, args.seed, args.epochs, args.batch_size, args.patience)
        all_metrics.extend(metrics)
        all_predictions.extend(predictions)
        all_runs.append(run)
        print(json.dumps(run, ensure_ascii=False), flush=True)
    write_csv(outdir / 'metrics.csv', all_metrics)
    write_csv(outdir / 'predictions.csv', all_predictions)
    write_csv(outdir / 'runs.csv', all_runs)
    config = vars(args).copy()
    config['outdir'] = str(config['outdir'])
    (outdir / 'run_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'Wrote model results to {outdir}', flush=True)


if __name__ == '__main__':
    main()
