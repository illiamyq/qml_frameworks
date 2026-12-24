"""Wspólne metryki, pomiar czasu i ocena modelu, niezależne od frameworka."""

import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score


class Timer:
    """Kontekst mierzący czas ścienny; wynik w sekundach w atrybucie `elapsed`."""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._start
        return False


def positive_score(model, X):
    """Ciągły wynik dla klasy 1: decision_function, a gdy go brak, predict_proba."""
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X)).ravel()
    return np.asarray(model.predict_proba(X))[:, 1]


def count_params(model):
    """Liczba trenowalnych parametrów lub None (np. SVM z jądrem)."""
    if hasattr(model, "n_params"):
        return int(model.n_params)
    if hasattr(model, "coefs_"):
        return int(sum(w.size for w in (*model.coefs_, *model.intercepts_)))
    if hasattr(model, "coef_"):
        return int(model.coef_.size + np.size(model.intercept_))
    return None


def classification_metrics(y_true, y_pred, score):
    """Accuracy, F1 i ROC-AUC dla klasy 1 (benign) oraz czułość dla klasy 0 (malignant)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, score),
        "recall_malignant": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
    }


def evaluate(model, data):
    """Trenuje model na `data` (PreparedData) i zwraca metryki testowe, czasy i liczbę parametrów."""
    with Timer() as fit:
        model.fit(data.X_train, data.y_train)
    with Timer() as inference:
        y_pred = model.predict(data.X_test)
    return {
        **classification_metrics(data.y_test, y_pred, positive_score(model, data.X_test)),
        "fit_time_s": fit.elapsed,
        "predict_time_s": inference.elapsed,
        "n_params": count_params(model),
    }
