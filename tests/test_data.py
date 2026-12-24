import numpy as np
import pytest

from qml_benchmarks.data import load_raw, prepare_data, prepare_moons


def test_raw_dataset_shape():
    X, y, features, targets = load_raw()
    assert X.shape == (569, 30)
    assert set(np.unique(y)) == {0, 1}
    assert len(features) == 30 and targets == ["malignant", "benign"]


@pytest.mark.parametrize("n_qubits", [2, 4, 8])
def test_shapes_and_range(n_qubits):
    d = prepare_data(n_qubits=n_qubits)
    assert d.X_train.shape[1] == d.X_test.shape[1] == n_qubits
    assert len(d.X_train) + len(d.X_test) == 569
    for A in (d.X_train, d.X_test):
        assert A.min() >= 0.0 and A.max() <= np.pi


def test_reproducible():
    a, b = prepare_data(seed=7), prepare_data(seed=7)
    assert np.array_equal(a.X_train, b.X_train)
    assert np.array_equal(a.X_test, b.X_test)


def test_stratified_and_subsampled():
    full = prepare_data()
    small = prepare_data(train_size=50)
    assert len(small.y_train) == 50
    assert np.array_equal(full.y_test, small.y_test)
    overall = np.mean(load_raw()[1])
    assert abs(np.mean(small.y_train) - overall) < 0.05
    assert abs(np.mean(full.y_test) - overall) < 0.05


def test_moons():
    a, b = prepare_moons(train_size=40, seed=1), prepare_moons(train_size=40, seed=1)
    assert a.X_train.shape == (40, 2) and a.X_test.shape == (200, 2)
    assert np.array_equal(a.X_train, b.X_train)
    for A in (a.X_train, a.X_test):
        assert A.min() >= 0.0 and A.max() <= np.pi
