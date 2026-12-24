import time

import numpy as np
import pytest

from qml_benchmarks.baselines import make_baseline
from qml_benchmarks.data import prepare_data
from qml_benchmarks.metrics import (
    Timer,
    classification_metrics,
    count_params,
    evaluate,
    positive_score,
)


def test_classification_metrics_known_values():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    m = classification_metrics(y_true, y_pred, np.array([0.1, 0.6, 0.5, 0.9]))
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.8)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["recall_malignant"] == pytest.approx(0.5)


def test_timer():
    with Timer() as t:
        time.sleep(0.02)
    assert 0.01 < t.elapsed < 1.0


def test_positive_score_from_predict_proba():
    class Model:
        def predict_proba(self, X):
            return np.column_stack([1 - X, X])

    x = np.array([0.2, 0.7])
    assert np.allclose(positive_score(Model(), x), x)


def test_count_params():
    d = prepare_data(n_qubits=4, train_size=50)
    fitted = {n: make_baseline(n).fit(d.X_train, d.y_train) for n in ("logreg", "svm_rbf", "mlp")}
    assert count_params(fitted["logreg"]) == 4 + 1
    assert count_params(fitted["mlp"]) == (4 * 8 + 8) + (8 + 1)
    assert count_params(fitted["svm_rbf"]) is None

    class Quantum:
        n_params = 16

    assert count_params(Quantum()) == 16


def test_evaluate_keys():
    r = evaluate(make_baseline("logreg"), prepare_data(train_size=50))
    assert set(r) == {
        "accuracy", "f1", "roc_auc", "recall_malignant", "fit_time_s", "predict_time_s", "n_params",
    }
    assert r["fit_time_s"] > 0 and r["predict_time_s"] > 0
