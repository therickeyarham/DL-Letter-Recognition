"""Train the custom CNN (baseline) and MobileNetV2 (transfer learning) on EMNIST Letters.

Usage (from the project folder, with the .venv selected in VS Code):
    python src/train.py                  # train both models, then evaluate on the test set
    python src/train.py --model cnn      # only the custom CNN
    python src/train.py --model mobilenet
    python src/train.py --quick          # tiny run (10% data, 1 epoch) to check everything works

Checkpoints go to models/<id>.pt. The best epoch on the validation set is kept and saved
after every epoch, so stopping with Ctrl+C keeps the best model trained so far.
"""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import batches, load_emnist
from evaluate import evaluate_all
from models import MODELS_DIR, LetterCNN, TransferNet, checkpoint_path, count_params


def fmt_time(s):
    s = int(s)
    return f'{s // 3600}h{s % 3600 // 60:02d}m' if s >= 3600 else f'{s // 60}m{s % 60:02d}s'


@torch.no_grad()
def val_metrics(model, X, y, bs=512):
    model.eval()
    loss, correct = 0.0, 0
    for xb, yb in batches(X, y, bs):
        out = model(xb)
        loss += F.cross_entropy(out, yb, reduction='sum').item()
        correct += (out.argmax(1) == yb).sum().item()
    return loss / len(X), correct / len(X)


def fit(model, model_id, D, epochs, lr, phase, run, bs):
    """Train for `epochs`. `run` holds history, best weights and checkpoint info across phases."""
    if epochs <= 0:
        return
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = math.ceil(len(D['Xtr']) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.2)
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        tl = tc = n = 0
        for b, (xb, yb) in enumerate(batches(D['Xtr'], D['ytr'], bs, shuffle=True, augment=True)):
            out = model(xb)
            loss = F.cross_entropy(out, yb, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(yb)
            tc += (out.argmax(1) == yb).sum().item()
            n += len(yb)
            if b % 20 == 0 or b == steps - 1:
                el = time.time() - t0
                eta = el / (b + 1) * (steps - b - 1)
                print(f'\r  [{phase}] epoch {ep + 1}/{epochs}  batch {b + 1}/{steps}  '
                      f'loss {tl / n:.4f}  acc {tc / n:.4f}  elapsed {fmt_time(el)}  ETA {fmt_time(eta)}   ',
                      end='', flush=True)
        vl, va = val_metrics(model, D['Xval'], D['yval'])
        h = run['history']
        for k, v in zip(['train_loss', 'train_acc', 'val_loss', 'val_acc'], [tl / n, tc / n, vl, va]):
            h[k].append(round(float(v), 5))
        improved = va > run['best_acc']
        if improved:
            run['best_acc'], run['best_state'] = va, copy.deepcopy(model.state_dict())
        print(f'\n  [{phase}] epoch {ep + 1}/{epochs} done in {fmt_time(time.time() - t0)} | '
              f'val loss {vl:.4f}  val acc {va:.4f}' + ('  * best so far, saved' if improved else ''))
        torch.save({'arch': model_id, 'config': run['config'], 'state_dict': run['best_state'],
                    'history': h, 'best_val_acc': run['best_acc'], 'schedule': run['schedule'],
                    'train_time_s': round(time.time() - run['t_start'], 1)}, checkpoint_path(model_id))
    model.load_state_dict(run['best_state'])


def new_run(config, schedule):
    return {'history': {k: [] for k in ['train_loss', 'train_acc', 'val_loss', 'val_acc']},
            'best_acc': -1.0, 'best_state': None, 'config': config, 'schedule': schedule, 't_start': time.time()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', choices=['all', 'cnn', 'mobilenet'], default='all')
    ap.add_argument('--cnn-epochs', type=int, default=10)
    ap.add_argument('--mnet-head-epochs', type=int, default=1, help='epochs training only the new head')
    ap.add_argument('--mnet-epochs', type=int, default=4, help='epochs fine-tuning the whole network')
    ap.add_argument('--mnet-size', type=int, default=64, help='MobileNetV2 input size (96 is better but slower)')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--subset', type=float, default=1.0, help='fraction of training data to use')
    ap.add_argument('--quick', action='store_true', help='10%% of data, 1 epoch per phase')
    ap.add_argument('--threads', type=int, default=0, help='CPU threads (0 = PyTorch default)')
    args = ap.parse_args()
    if args.quick:
        args.subset, args.cnn_epochs, args.mnet_head_epochs, args.mnet_epochs = 0.1, 1, 0, 1
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    np.random.seed(42)
    MODELS_DIR.mkdir(exist_ok=True)

    data = load_emnist()
    Xtr, ytr = data['X_train'], data['y_train']
    if args.subset < 1:
        keep = np.random.default_rng(0).permutation(len(Xtr))[: int(len(Xtr) * args.subset)]
        Xtr, ytr = Xtr[keep], ytr[keep]
    Xval, yval = data['X_val'], data['y_val']
    if args.quick:
        Xval, yval = Xval[::5], yval[::5]
    D = {'Xtr': torch.from_numpy(Xtr), 'ytr': torch.from_numpy(ytr),
         'Xval': torch.from_numpy(Xval), 'yval': torch.from_numpy(yval)}
    mean, std = float(Xtr.mean() / 255), float((Xtr / 255).std())
    print(f'train {len(Xtr):,} | val {len(Xval):,} | test {len(data["X_test"]):,} | '
          f'CPU threads {torch.get_num_threads()} | pixel mean {mean:.4f} std {std:.4f}')

    if args.model in ('all', 'cnn'):
        print('\n=== Custom CNN (from scratch) ===')
        model = LetterCNN(mean=mean, std=std)
        print(f'parameters: {count_params(model):,}')
        run = new_run({}, f'{args.cnn_epochs} epoch(s) from scratch')
        fit(model, 'cnn', D, args.cnn_epochs, 3e-3, 'CNN', run, args.batch_size)
        print(f'Custom CNN finished in {fmt_time(time.time() - run["t_start"])}, best val acc {run["best_acc"]:.4f}')

    if args.model in ('all', 'mobilenet'):
        print(f'\n=== MobileNetV2 (ImageNet-pretrained, input {args.mnet_size}x{args.mnet_size}) ===')
        model = TransferNet(size=args.mnet_size, pretrained=True)
        print(f'parameters: {count_params(model):,}')
        run = new_run({'size': args.mnet_size},
                      f'{args.mnet_head_epochs} epoch(s) head only + {args.mnet_epochs} epoch(s) full fine-tune, '
                      f'{args.mnet_size}px input')
        for p in model.backbone.features.parameters():
            p.requires_grad = False
        fit(model, 'mobilenet', D, args.mnet_head_epochs, 2e-3, 'MobileNetV2 head', run, args.batch_size)
        for p in model.backbone.features.parameters():
            p.requires_grad = True
        fit(model, 'mobilenet', D, args.mnet_epochs, 1e-3, 'MobileNetV2 fine-tune', run, args.batch_size)
        print(f'MobileNetV2 finished in {fmt_time(time.time() - run["t_start"])}, best val acc {run["best_acc"]:.4f}')

    print('\n=== Evaluating on the held-out test set ===')
    evaluate_all(data)


if __name__ == '__main__':
    main()
