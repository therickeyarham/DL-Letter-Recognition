"""EMNIST Letters loading, train/val split, augmentation and batching."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from models import ROOT

DATA_DIR = ROOT / 'data'
CACHE = DATA_DIR / 'emnist_letters.npz'


def load_emnist(seed=42, val_frac=0.1):
    """Returns a dict of uint8 image arrays (N, 28, 28) and int64 labels 0..25."""
    if CACHE.exists():
        d = np.load(CACHE)
        X_all, y_all, X_test, y_test = d['X_all'], d['y_all'], d['X_test'], d['y_test']
    else:
        import torchvision
        print('Downloading EMNIST (about 560 MB, first run only)...')
        try:
            tr = torchvision.datasets.EMNIST(str(DATA_DIR), split='letters', train=True, download=True)
            te = torchvision.datasets.EMNIST(str(DATA_DIR), split='letters', train=False, download=True)
        except Exception as e:
            raise SystemExit(
                f'EMNIST download failed: {e}\n'
                'Download "gzip.zip" manually from https://www.nist.gov/itl/products-and-services/emnist-dataset\n'
                f'and put it in {DATA_DIR / "EMNIST" / "raw"}, then run again.')
        # raw EMNIST images are stored transposed -> orientation correction
        X_all = np.ascontiguousarray(tr.data.numpy().transpose(0, 2, 1))
        X_test = np.ascontiguousarray(te.data.numpy().transpose(0, 2, 1))
        y_all, y_test = tr.targets.numpy() - 1, te.targets.numpy() - 1   # labels 1..26 -> 0..25
        np.savez_compressed(CACHE, X_all=X_all, y_all=y_all, X_test=X_test, y_test=y_test)
        print(f'Cached dataset to {CACHE}')

    # stratified train / validation split
    rng = np.random.default_rng(seed)
    val_idx = np.concatenate([rng.permutation(np.where(y_all == c)[0])[: int(val_frac * (y_all == c).sum())]
                              for c in range(26)])
    mask = np.ones(len(y_all), bool)
    mask[val_idx] = False
    return {
        'X_train': X_all[mask], 'y_train': y_all[mask].astype(np.int64),
        'X_val': X_all[val_idx], 'y_val': y_all[val_idx].astype(np.int64),
        'X_test': X_test, 'y_test': y_test.astype(np.int64),
    }


def random_affine(x, max_rot=12, scale=(0.9, 1.1), max_shift=0.10, max_shear=0.15):
    """Random rotation, scale, shear and shift for a batch (B, 1, H, W)."""
    B, d = x.size(0), x.device
    ang = (torch.rand(B, device=d) * 2 - 1) * math.radians(max_rot)
    s = torch.empty(B, device=d).uniform_(*scale)
    sh = (torch.rand(B, device=d) * 2 - 1) * max_shear
    tx = (torch.rand(B, device=d) * 2 - 1) * max_shift * 2   # grid coordinates span [-1, 1]
    ty = (torch.rand(B, device=d) * 2 - 1) * max_shift * 2
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=d)
    theta[:, 0, 0] = cos / s
    theta[:, 0, 1] = (-sin + sh) / s
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin / s
    theta[:, 1, 1] = cos / s
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode='zeros')


def batches(X, y, bs, shuffle=False, augment=False):
    """X: uint8 tensor (N, 28, 28), y: int64 tensor (N,). Yields float batches in [0, 1]."""
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for i in range(0, len(X), bs):
        j = idx[i:i + bs]
        xb = X[j].float().div(255).unsqueeze(1)
        if augment:
            xb = random_affine(xb)
        yield xb, y[j]
