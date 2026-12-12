"""Model definitions shared by training, evaluation and the Flask app.

Both models take a (B, 1, 28, 28) float tensor in [0, 1] (white ink on black)
and return 26 logits. Normalization happens inside each model.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

CLASSES = [chr(ord('A') + i) for i in range(26)]
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / 'models'
MODEL_NAMES = {'cnn': 'Custom CNN', 'mobilenet': 'MobileNetV2'}


def conv_block(cin, cout, p=0.25):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout(p))


class LetterCNN(nn.Module):
    """Baseline: custom CNN trained from scratch."""

    def __init__(self, n_classes=26, mean=0.1722, std=0.3309):
        super().__init__()
        self.register_buffer('mean', torch.tensor(float(mean)))
        self.register_buffer('std', torch.tensor(float(std)))
        self.features = nn.Sequential(conv_block(1, 32), conv_block(32, 64), conv_block(64, 128))  # 28 -> 14 -> 7 -> 3
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 256, bias=False), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.features((x - self.mean) / self.std))


class TransferNet(nn.Module):
    """Improved: ImageNet-pretrained MobileNetV2 with a new 26-way head."""

    def __init__(self, n_classes=26, size=64, pretrained=True):
        super().__init__()
        self.size = size
        weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.mobilenet_v2(weights=weights)
        self.backbone.classifier[1] = nn.Linear(self.backbone.last_channel, n_classes)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=(self.size, self.size), mode='bilinear', align_corners=False)
        x = x.repeat(1, 3, 1, 1)  # grayscale -> 3 channels
        return self.backbone((x - self.mean) / self.std)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def checkpoint_path(model_id):
    return MODELS_DIR / f'{model_id}.pt'


def load_checkpoint(model_id, device='cpu'):
    """Rebuild a trained model from models/<id>.pt. Returns (model, checkpoint dict)."""
    ckpt = torch.load(checkpoint_path(model_id), map_location=device, weights_only=False)
    if model_id == 'cnn':
        model = LetterCNN()
    else:
        model = TransferNet(size=ckpt['config']['size'], pretrained=False)
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device).eval(), ckpt
