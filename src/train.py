"""Train both models on EMNIST Letters, then evaluate them on the test set.

Usage:  python src/train.py                 (both models)
        python src/train.py --model cnn     (only one: cnn or mobilenet)

Steps
  1. Load EMNIST Letters and split it into train / validation / test.
  2. Custom CNN: train from scratch for 10 epochs.
  3. MobileNetV2 (ImageNet-pretrained):
       a. 1 epoch training only the new 26-class head (backbone frozen)
       b. 4 epochs fine-tuning the whole network
  4. Keep the epoch with the best validation accuracy -> models/<id>.pt
  5. Evaluate both models on the test set (evaluate.py).
"""
import argparse
import copy
import time

import torch
import torch.nn.functional as F

from data import batches, load_emnist
from evaluate import evaluate_all
from models import MODELS_DIR, LetterCNN, TransferNet, checkpoint_path

BATCH = 128


@torch.no_grad()
def validate(model, X, y):
    """Validation loss and accuracy."""
    model.eval()
    loss = correct = 0
    for xb, yb in batches(X, y, 512):
        out = model(xb)
        loss += F.cross_entropy(out, yb, reduction='sum').item()
        correct += (out.argmax(1) == yb).sum().item()
    return loss / len(X), correct / len(X)


def train(model, model_id, D, epochs, lr, log):
    """Train `model` for `epochs`. `log` keeps history and the best weights across calls."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = (len(D['Xtr']) + BATCH - 1) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.2)

    for ep in range(epochs):
        model.train()
        total_loss = correct = seen = 0
        for xb, yb in batches(D['Xtr'], D['ytr'], BATCH, shuffle=True, augment=True):
            out = model(xb)
            loss = F.cross_entropy(out, yb, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            seen += len(yb)

        val_loss, val_acc = validate(model, D['Xval'], D['yval'])
        h = log['history']
        h['train_loss'].append(round(total_loss / seen, 5))
        h['train_acc'].append(round(correct / seen, 5))
        h['val_loss'].append(round(val_loss, 5))
        h['val_acc'].append(round(val_acc, 5))
        print(f'  epoch {ep + 1}/{epochs}  val loss {val_loss:.4f}  val acc {val_acc:.4f}')

        if val_acc > log['best_acc']:   # keep the best epoch and save it
            log['best_acc'], log['best_state'] = val_acc, copy.deepcopy(model.state_dict())
            torch.save({'arch': model_id, 'config': log['config'], 'state_dict': log['best_state'],
                        'history': h, 'best_val_acc': val_acc, 'schedule': log['schedule'],
                        'train_time_s': round(time.time() - log['start'], 1)}, checkpoint_path(model_id))
    model.load_state_dict(log['best_state'])


def new_log(config, schedule):
    return {'history': {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []},
            'best_acc': -1.0, 'best_state': None, 'config': config, 'schedule': schedule, 'start': time.time()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['all', 'cnn', 'mobilenet'], default='all')
    which = ap.parse_args().model
    torch.manual_seed(42)
    MODELS_DIR.mkdir(exist_ok=True)

    # 1. data
    data = load_emnist()
    D = {'Xtr': torch.from_numpy(data['X_train']), 'ytr': torch.from_numpy(data['y_train']),
         'Xval': torch.from_numpy(data['X_val']), 'yval': torch.from_numpy(data['y_val'])}
    pixels = D['Xtr'].float() / 255   # mean / std used to normalize the CNN input
    print(f'train {len(D["Xtr"]):,} | val {len(D["Xval"]):,} | test {len(data["X_test"]):,}')

    # 2. custom CNN from scratch
    if which in ('all', 'cnn'):
        print('\n=== Custom CNN ===')
        model = LetterCNN(mean=pixels.mean().item(), std=pixels.std().item())
        log = new_log({}, '10 epoch(s) from scratch')
        train(model, 'cnn', D, epochs=10, lr=3e-3, log=log)
        print(f'best val acc {log["best_acc"]:.4f}')

    # 3. MobileNetV2 transfer learning
    if which in ('all', 'mobilenet'):
        print('\n=== MobileNetV2 ===')
        model = TransferNet(size=64, pretrained=True)
        log = new_log({'size': 64}, '1 epoch(s) head only + 4 epoch(s) full fine-tune, 64px input')
        model.backbone.features.requires_grad_(False)      # a. train the new head only
        train(model, 'mobilenet', D, epochs=1, lr=2e-3, log=log)
        model.backbone.features.requires_grad_(True)       # b. fine-tune everything
        train(model, 'mobilenet', D, epochs=4, lr=1e-3, log=log)
        print(f'best val acc {log["best_acc"]:.4f}')

    # 5. test-set evaluation
    print('\n=== Test set ===')
    evaluate_all(data)


if __name__ == '__main__':
    main()
