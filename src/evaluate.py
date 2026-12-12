"""Evaluate every trained model on the EMNIST test set and write the website's data files.

Usage:  python src/evaluate.py

Writes to models/:
    metrics.json   accuracy, precision, recall, F1, confusion matrix, training history (for the website)
    samples.json   real test images for the website's "Test sample" button
    report.txt     the full classification reports
    plots/*.png    training curves, confusion matrices, per-class F1, misclassified examples
"""
import base64
import datetime
import json
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from data import batches, load_emnist
from models import CLASSES, MODEL_NAMES, MODELS_DIR, checkpoint_path, count_params, load_checkpoint

COLORS = {'cnn': '#257de0', 'mobilenet': '#f47230'}


@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    Xt, dummy = torch.from_numpy(X), torch.zeros(len(X), dtype=torch.long)
    return torch.cat([model(xb).argmax(1) for xb, _ in batches(Xt, dummy, bs)]).numpy()


@torch.no_grad()
def cpu_latency_ms(model, runs=50):
    x = torch.rand(1, 1, 28, 28)
    for _ in range(5):
        model(x)
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    return (time.perf_counter() - t0) / runs * 1000


def top_confusions(cm, k=10):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off, axis=None)[::-1][:k]
    return [{'true': CLASSES[i // 26], 'pred': CLASSES[i % 26], 'count': int(off.flat[i])} for i in flat if off.flat[i] > 0]


def save_plots(entries, preds, data):
    out = MODELS_DIR / 'plots'
    out.mkdir(exist_ok=True)
    # training curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for e in entries:
        h, c = e['history'], COLORS[e['id']]
        ep = range(1, len(h['val_acc']) + 1)
        axes[0].plot(ep, h['train_acc'], '--', color=c, label=f'{e["name"]} train')
        axes[0].plot(ep, h['val_acc'], '-', color=c, label=f'{e["name"]} val')
        axes[1].plot(ep, h['train_loss'], '--', color=c, label=f'{e["name"]} train')
        axes[1].plot(ep, h['val_loss'], '-', color=c, label=f'{e["name"]} val')
    axes[0].set_title('Accuracy')
    axes[1].set_title('Loss (train includes augmentation + label smoothing)')
    for ax in axes:
        ax.set_xlabel('epoch'); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / 'training_curves.png', dpi=130); plt.close(fig)

    # confusion matrices
    for e in entries:
        cm = np.array(e['confusion'])
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.imshow(cm, cmap='Blues')
        for i in range(26):
            for j in range(26):
                if i != j and cm[i, j] >= 10:
                    ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=6, color='black')
        ax.set_xticks(range(26)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(26)); ax.set_yticklabels(CLASSES)
        ax.set_xlabel('predicted'); ax.set_ylabel('true')
        ax.set_title(f'{e["name"]} confusion matrix (test, off-diagonal counts >= 10 shown)')
        fig.tight_layout(); fig.savefig(out / f'confusion_{e["id"]}.png', dpi=130); plt.close(fig)

    # per-class F1
    fig, ax = plt.subplots(figsize=(14, 3.8))
    w = 0.8 / len(entries)
    for k, e in enumerate(entries):
        ax.bar(np.arange(26) + (k - (len(entries) - 1) / 2) * w, e['per_class']['f1'], w, label=e['name'], color=COLORS[e['id']])
    ax.set_xticks(range(26)); ax.set_xticklabels(CLASSES)
    ax.set_ylim(max(0, min(min(e['per_class']['f1']) for e in entries) - 0.03), 1)
    ax.set_title('Per-class F1 on the test set'); ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(out / 'f1_per_class.png', dpi=130); plt.close(fig)

    # misclassified examples
    rng = np.random.default_rng(0)
    for e in entries:
        wrong = np.where(preds[e['id']] != data['y_test'])[0]
        if len(wrong) == 0:
            continue
        fig, axes = plt.subplots(2, 12, figsize=(14, 3))
        for ax, i in zip(axes.flat, rng.choice(wrong, min(24, len(wrong)), replace=False)):
            ax.imshow(data['X_test'][i], cmap='gray')
            ax.set_title(f'{CLASSES[data["y_test"][i]]}->{CLASSES[preds[e["id"]][i]]}', fontsize=9)
            ax.axis('off')
        for ax in axes.flat:
            ax.axis('off')
        fig.suptitle(f'{e["name"]} mistakes (true -> predicted)')
        fig.tight_layout(); fig.savefig(out / f'mistakes_{e["id"]}.png', dpi=130); plt.close(fig)
    print(f'Plots saved to {out}')


def evaluate_all(data=None):
    data = data or load_emnist()
    X, y = data['X_test'], data['y_test']
    entries, preds, reports = [], {}, []
    for mid in ['cnn', 'mobilenet']:
        if not checkpoint_path(mid).exists():
            print(f'{checkpoint_path(mid).name} not found, skipping {MODEL_NAMES[mid]}')
            continue
        model, ckpt = load_checkpoint(mid)
        t0 = time.time()
        p = predict(model, X)
        preds[mid] = p
        acc = float((p == y).mean())
        rep = classification_report(y, p, labels=range(26), target_names=CLASSES, output_dict=True, zero_division=0)
        text = classification_report(y, p, labels=range(26), target_names=CLASSES, digits=4, zero_division=0)
        cm = confusion_matrix(y, p, labels=range(26))
        print(f'\n===== {MODEL_NAMES[mid]} | test accuracy {acc:.4f} ({time.time() - t0:.0f}s) =====\n{text}')
        reports.append(f'===== {MODEL_NAMES[mid]} =====\nTest accuracy: {acc:.4f}\nSchedule: {ckpt["schedule"]}\n{text}')
        entries.append({
            'id': mid, 'name': MODEL_NAMES[mid], 'params': count_params(model),
            'size_mb': round(checkpoint_path(mid).stat().st_size / 1e6, 2),
            'cpu_ms': round(cpu_latency_ms(model), 3),
            'train_time_s': ckpt.get('train_time_s', 0), 'epochs': len(ckpt['history']['val_acc']),
            'schedule': ckpt['schedule'], 'best_val_acc': round(ckpt['best_val_acc'], 5),
            'test': {'accuracy': round(acc, 5),
                     'macro_precision': round(rep['macro avg']['precision'], 5),
                     'macro_recall': round(rep['macro avg']['recall'], 5),
                     'macro_f1': round(rep['macro avg']['f1-score'], 5)},
            'per_class': {k: [round(rep[c][src], 5) for c in CLASSES]
                          for k, src in [('precision', 'precision'), ('recall', 'recall'), ('f1', 'f1-score')]},
            'support': [int(rep[c]['support']) for c in CLASSES],
            'confusion': cm.tolist(), 'history': ckpt['history'], 'top_confusions': top_confusions(cm, 10)})
    if not entries:
        print('No trained models found. Run: python src/train.py')
        return

    metrics = {
        'generated': datetime.datetime.now().isoformat(timespec='seconds'),
        'classes': CLASSES,
        'dataset': {'name': 'EMNIST Letters', 'train': len(data['X_train']), 'val': len(data['X_val']), 'test': len(X)},
        'device': 'CPU',
        'models': entries,
    }
    if 'cnn' in preds and 'mobilenet' in preds:
        wc, wm = preds['cnn'] != y, preds['mobilenet'] != y
        metrics['agreement'] = {'both_wrong': int((wc & wm).sum()), 'only_cnn_wrong': int((wc & ~wm).sum()),
                                'only_mobilenet_wrong': int((~wc & wm).sum())}
        diff = (entries[1]['test']['accuracy'] - entries[0]['test']['accuracy']) * 100
        print(f'MobileNetV2 - CNN test accuracy: {diff:+.2f} percentage points')
        print('Agreement:', metrics['agreement'])
    for e in entries:
        print(f'{e["name"]} most confused (true->pred): ' +
              ', '.join(f'{d["true"]}->{d["pred"]} ({d["count"]})' for d in e['top_confusions'][:8]))

    (MODELS_DIR / 'metrics.json').write_text(json.dumps(metrics))
    (MODELS_DIR / 'report.txt').write_text('\n\n'.join(reports))
    rng = np.random.default_rng(1)
    samples = [{'label': int(c), 'pixels': base64.b64encode(X[i].tobytes()).decode()}
               for c in range(26) for i in rng.choice(np.where(y == c)[0], 4, replace=False)]
    (MODELS_DIR / 'samples.json').write_text(json.dumps(samples))
    save_plots(entries, preds, data)
    print(f'Wrote metrics.json, samples.json and report.txt to {MODELS_DIR}')


if __name__ == '__main__':
    evaluate_all()
