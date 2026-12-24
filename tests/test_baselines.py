import numpy as np
import pytest

from qml_benchmarks.baselines import BASELINES, make_baseline
from qml_benchmarks.data import prepare_data
from qml_benchmarks.metrics import evaluate


@pytest.fixture(scope="module")
def data():
    return prepare_data(n_qubits=4, train_size=100)


@pytest.mark.parametrize("name", BASELINES)
def test_baseline_beats_majority_class(name, data):
    result = evaluate(make_baseline(name), data)
    majority = max(np.mean(data.y_test), 1 - np.mean(data.y_test))
    assert result["accuracy"] > majority + 0.1
    assert result["roc_auc"] > 0.9


@pytest.mark.parametrize("name", BASELINES)
def test_baseline_reproducible(name, data):
    a, b = (make_baseline(name, seed=3).fit(data.X_train, data.y_train) for _ in range(2))
    assert np.array_equal(a.predict(data.X_test), b.predict(data.X_test))


@pytest.mark.parametrize("name", ["logreg", "mlp"])
def test_predict_proba(name, data):
    p = make_baseline(name).fit(data.X_train, data.y_train).predict_proba(data.X_test)
    assert p.shape == (len(data.y_test), 2)
    assert p.min() >= 0 and p.max() <= 1
    assert np.allclose(p.sum(axis=1), 1)


def test_unknown_baseline():
    with pytest.raises(ValueError):
        make_baseline("xgboost")
