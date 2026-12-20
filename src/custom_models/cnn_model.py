"""CNN command classifier on 64x160 log-Mel spectrogram images.

    input (1, 64, 160)
    -> 3 x [Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2]   channels 16, 32, 64
    -> Conv 3x3 (128) -> BatchNorm -> ReLU -> global average pool
    -> Dropout -> Linear(128 -> 64) -> ReLU -> Dropout -> Linear(64 -> 7 classes)
Loss: cross-entropy (softmax over 7 classes). Optimiser: Adam. Training adds SpecAugment-style
time and frequency masking.
"""
from src.custom_models.torch_classifier import TorchClassifier
from src.custom_models.base import LABELS


def _block(nn, c_in, c_out, pool=True):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU()]
    return layers + ([nn.MaxPool2d(2)] if pool else [])


class CNNClassifier(TorchClassifier):
    name = "cnn"
    feature = "log_mel"
    hparams = {"channels": (16, 32, 64, 128), "dropout": 0.3}

    def build_net(self, channels, dropout):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                layers, c_in = [], 1
                for i, c in enumerate(channels):
                    layers += _block(nn, c_in, c, pool=i < len(channels) - 1)
                    c_in = c
                self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
                self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_in, 64), nn.ReLU(),
                                          nn.Dropout(dropout), nn.Linear(64, len(LABELS)))

            def forward(self, x):
                return self.head(self.features(x.unsqueeze(1)))

        return Net()

    def train_transform(self, xb):
        """SpecAugment: zero one random band of up to 8 mel bins and up to 20 frames per clip."""
        import torch
        xb = xb.clone()
        n, f, t = xb.shape
        for i in range(n):
            f0 = int(torch.randint(0, f - 8, (1,))); xb[i, f0:f0 + int(torch.randint(0, 9, (1,)))] = 0
            t0 = int(torch.randint(0, t - 20, (1,))); xb[i, :, t0:t0 + int(torch.randint(0, 21, (1,)))] = 0
        return xb
