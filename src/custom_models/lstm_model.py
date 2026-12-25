"""LSTM command classifier on MFCC(+delta) frame sequences.

    input (frames, 39)
    -> 2-layer bidirectional LSTM, 128 units per direction, dropout 0.3 between layers
       (padded batches are packed, so padding frames never reach the LSTM)
    -> mean + max pooling over the real frames (512 values)
    -> Dropout -> Linear(512 -> 7 classes)
Loss: cross-entropy. Optimiser: Adam.
"""
from src.custom_models.torch_classifier import TorchClassifier
from src.custom_models.base import LABELS
from src.custom_models.feature_extraction import N_MFCC_SEQ


class LSTMClassifier(TorchClassifier):
    name = "lstm"
    feature = "mfcc_seq"
    sequence_input = True
    hparams = {"hidden": 128, "layers": 2, "dropout": 0.3}

    def build_net(self, hidden, layers, dropout):
        import torch
        import torch.nn as nn
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(3 * N_MFCC_SEQ, hidden, num_layers=layers, batch_first=True,
                                    bidirectional=True, dropout=dropout if layers > 1 else 0)
                self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, len(LABELS)))

            def forward(self, x, lengths):
                packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
                out, _ = self.lstm(packed)
                out, _ = pad_packed_sequence(out, batch_first=True)
                mask = (torch.arange(out.shape[1], device=out.device)[None, :]
                        < lengths.to(out.device)[:, None]).unsqueeze(-1)
                mean = (out * mask).sum(1) / lengths.to(out.device)[:, None]
                mx = out.masked_fill(~mask, float("-inf")).max(1).values
                return self.head(torch.cat([mean, mx], 1))

        return Net()
