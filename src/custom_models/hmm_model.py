"""HMM command classifier: one Gaussian HMM per class over MFCC(+delta) sequences.

Hidden states model the sound segments of a phrase; transition probabilities how they follow
each other; diagonal-Gaussian emissions how each segment sounds. A clip is assigned to the
class whose HMM gives it the highest log-likelihood. The number of states is picked on the
validation set. Confidence = softmax of per-frame log-likelihoods across classes.
"""
import warnings

import joblib
import numpy as np
from hmmlearn.hmm import GaussianHMM

from src.custom_models.base import CommandClassifier, LABELS


class HMMClassifier(CommandClassifier):
    name = "hmm"
    feature = "mfcc_seq"

    def __init__(self, n_states=None, n_iter=25):
        self.n_states, self.n_iter = n_states, n_iter
        self.search_log = []

    def _fit_states(self, X, y, n_states):
        models = {}
        for label in LABELS:
            seqs = [x for x, l in zip(X, y) if l == label]
            m = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=self.n_iter,
                            random_state=0, min_covar=1e-3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(np.vstack(seqs), lengths=[len(s) for s in seqs])
            models[label] = m
        return models

    def fit(self, X, y, X_val=None, y_val=None):
        y = list(y)
        candidates = [self.n_states] if self.n_states else [3, 5, 8]
        best = (-1.0, None, None)
        for n in candidates:
            self.models = self._fit_states(X, y, n)
            if X_val is None or len(candidates) == 1:
                best = (0.0, n, self.models)
                break
            acc = float(np.mean(np.array(LABELS)[self.predict_proba(X_val).argmax(1)] == np.array(y_val)))
            self.search_log.append({"n_states": n, "val_accuracy": acc})
            if acc > best[0]:
                best = (acc, n, self.models)
        _, self.n_states, self.models = best
        return self

    def predict_proba(self, X):
        out = np.zeros((len(X), len(LABELS)))
        for i, x in enumerate(X):
            ll = np.array([self.models[l].score(x) for l in LABELS]) / max(len(x), 1)
            ll -= ll.max()
            out[i] = np.exp(ll) / np.exp(ll).sum()
        return out

    def save(self, path):
        joblib.dump({"n_states": self.n_states, "models": self.models, "search_log": self.search_log}, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        m = cls(d["n_states"])
        m.models, m.search_log = d["models"], d["search_log"]
        return m
