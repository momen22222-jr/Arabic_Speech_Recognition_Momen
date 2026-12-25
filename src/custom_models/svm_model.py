"""SVM command classifier on Momen's 208 MFCC/log-Mel statistics.

StandardScaler + SVC. The kernel (linear vs RBF), C and gamma are chosen on the validation set
(plain SVC, fast); the final model is wrapped in CalibratedClassifierCV for probabilities.
"""
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.custom_models.base import CommandClassifier, LABELS

GRID = ([{"kernel": "linear", "C": c} for c in (0.01, 0.1, 1, 10)] +
        [{"kernel": "rbf", "C": c, "gamma": g} for c in (1, 10, 100) for g in ("scale", 0.001, 0.01)])


class SVMClassifier(CommandClassifier):
    name = "svm"
    feature = "stats"

    def __init__(self, params=None):
        self.params = params
        self.search_log = []

    def _make(self, params, calibrated=False):
        svc = SVC(random_state=0, **params)
        if calibrated:
            svc = CalibratedClassifierCV(svc, ensemble=False, cv=3)
        return make_pipeline(StandardScaler(), svc)

    def fit(self, X, y, X_val=None, y_val=None):
        X, y = np.asarray(X), np.asarray(y)
        if self.params is None and X_val is not None:
            best = (-1.0, None)
            for params in GRID:
                acc = float(np.mean(self._make(params).fit(X, y).predict(np.asarray(X_val)) == np.asarray(y_val)))
                self.search_log.append({**params, "val_accuracy": acc})
                best = max(best, (acc, params), key=lambda t: t[0])
            self.params = best[1]
        self.pipeline = self._make(self.params or {"kernel": "rbf", "C": 10}, calibrated=True).fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.pipeline.predict_proba(np.asarray(X))
        order = [list(self.pipeline.classes_).index(l) for l in LABELS]
        return proba[:, order]

    def save(self, path):
        joblib.dump({"params": self.params, "pipeline": self.pipeline, "search_log": self.search_log}, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        m = cls(d["params"])
        m.pipeline, m.search_log = d["pipeline"], d["search_log"]
        return m
