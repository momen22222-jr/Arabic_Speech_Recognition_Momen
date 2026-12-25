"""Training loop shared by the CNN and LSTM classifiers.

Adam + cross-entropy, tracks train/validation loss and accuracy every epoch, keeps the weights
with the lowest validation loss and stops early when it has not improved for `patience` epochs
(the overfitting guard).
"""
import copy

import numpy as np

from src.custom_models.base import CommandClassifier, LABELS


def _pad_batch(seqs):
    import torch
    lengths = torch.tensor([len(s) for s in seqs])
    out = torch.zeros(len(seqs), int(lengths.max()), seqs[0].shape[1])
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.as_tensor(s)
    return out, lengths


class TorchClassifier(CommandClassifier):
    """Subclasses set `name`, `feature`, build_net(**hparams) and default `hparams`."""
    hparams: dict = {}
    sequence_input = False   # True: variable-length (frames, dims) sequences, padded per batch

    def __init__(self, device=None, **hparams):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hparams = {**self.hparams, **hparams}
        self.net = self.build_net(**self.hparams).to(self.device)
        self.history = []

    def build_net(self, **hparams):
        raise NotImplementedError

    def train_transform(self, xb):
        return xb

    def _batch(self, X, idx):
        import torch
        if self.sequence_input:
            xb, lengths = _pad_batch([X[i] for i in idx])
            return (xb.to(self.device), lengths)
        return (torch.as_tensor(np.stack([X[i] for i in idx])).to(self.device),)

    def _forward(self, X, idx, train=False):
        inputs = self._batch(X, idx)
        if train:
            inputs = (self.train_transform(inputs[0]),) + inputs[1:]
        return self.net(*inputs)

    def fit(self, X, y, X_val, y_val, epochs=40, batch_size=32, lr=1e-3, patience=8, seed=0):
        import torch
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        y_idx = torch.tensor([LABELS.index(l) for l in y], device=self.device)
        yv_idx = torch.tensor([LABELS.index(l) for l in y_val], device=self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss()
        best, best_state, waited = float("inf"), None, 0
        for epoch in range(1, epochs + 1):
            self.net.train()
            order = rng.permutation(len(X))
            tot, correct = 0.0, 0
            for s in range(0, len(order), batch_size):
                idx = order[s:s + batch_size]
                logits = self._forward(X, idx, train=True)
                loss = loss_fn(logits, y_idx[idx])
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss) * len(idx)
                correct += int((logits.argmax(1) == y_idx[idx]).sum())
            val_loss, val_acc = self._evaluate(X_val, yv_idx, loss_fn, batch_size)
            self.history.append({"epoch": epoch, "train_loss": tot / len(X), "train_accuracy": correct / len(X),
                                 "val_loss": val_loss, "val_accuracy": val_acc})
            if val_loss < best - 1e-4:
                best, best_state, waited = val_loss, copy.deepcopy(self.net.state_dict()), 0
            else:
                waited += 1
                if waited >= patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def _evaluate(self, X, y_idx, loss_fn, batch_size):
        import torch
        self.net.eval()
        tot, correct = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(X), batch_size):
                idx = np.arange(s, min(s + batch_size, len(X)))
                logits = self._forward(X, idx)
                tot += float(loss_fn(logits, y_idx[idx])) * len(idx)
                correct += int((logits.argmax(1) == y_idx[idx]).sum())
        return tot / len(X), correct / len(X)

    def predict_proba(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            out = [torch.softmax(self._forward(X, np.arange(s, min(s + 64, len(X)))), 1).cpu().numpy()
                   for s in range(0, len(X), 64)]
        return np.concatenate(out)

    def save(self, path):
        import torch
        torch.save({"hparams": self.hparams, "state_dict": self.net.state_dict(), "history": self.history}, path)

    @classmethod
    def load(cls, path, device=None):
        import torch
        d = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(device=device, **d["hparams"])
        m.net.load_state_dict(d["state_dict"])
        m.history = d["history"]
        m.net.eval()
        return m
