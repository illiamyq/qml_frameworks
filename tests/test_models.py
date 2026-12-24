import numpy as np
import pytest

from qml_benchmarks.models import get_model_class
from qml_benchmarks.spec import FEATURE_MAPS, READOUTS, Adam, CircuitSpec, TrainConfig

FRAMEWORKS = {"qiskit": "qiskit_machine_learning", "pennylane": "pennylane",
              "tensorcircuit": "tensorcircuit", "tfq": "tensorflow_quantum"}


@pytest.fixture(params=list(FRAMEWORKS))
def framework(request):
    pytest.importorskip(FRAMEWORKS[request.param])
    return request.param


def tolerance(framework):
    return 1e-4 if framework == "tfq" else 1e-8


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, (6, 3))
    return X, np.array([0, 1, 0, 1, 1, 0])


def reference_state(x, theta, kind="ry"):
    """Niezależny symulator NumPy, kubit 0 = najbardziej znaczący."""
    n = len(x)
    ry = lambda a: np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])
    rz = lambda a: np.diag([np.exp(-0.5j * a), np.exp(0.5j * a)])

    def one(psi, gate, q):
        return np.moveaxis(np.tensordot(gate, psi, axes=(1, q)), 0, q)

    def cnot(psi, c):
        out = psi.copy()
        index = [slice(None)] * n
        index[c] = 1
        out[tuple(index)] = np.flip(psi[tuple(index)], axis=c)
        return out

    psi = np.zeros((2,) * n, dtype=complex)
    psi[(0,) * n] = 1
    for i in range(n):
        psi = one(psi, ry(x[i]), i)
    if kind == "entangled":
        for i in range(n - 1):
            psi = cnot(psi, i)
        for i in range(n - 1):
            psi = one(psi, rz(x[i] * x[i + 1] / np.pi), i + 1)
    for layer in theta:
        for i in range(n):
            psi = one(one(psi, ry(layer[i, 0]), i), rz(layer[i, 1]), i)
        for i in range(n - 1):
            psi = cnot(psi, i)
    return psi


def reference_expectation(X, theta, qubits, kind="ry"):
    out = []
    for x in X:
        prob = np.abs(reference_state(x, theta, kind)) ** 2
        z = [np.moveaxis(prob, q, 0)[0].sum() - np.moveaxis(prob, q, 0)[1].sum() for q in qubits]
        out.append(np.mean(z))
    return np.array(out)


def bce(z, y):
    p = (1 - z) / 2
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


@pytest.mark.parametrize("readout", READOUTS)
def test_expectation_matches_reference(framework, readout, toy):
    spec = CircuitSpec(3, 2, readout)
    theta = spec.init_params(1)
    got = get_model_class(framework, "vqc")(spec).expectation(toy[0], theta)
    want = reference_expectation(toy[0], theta, spec.readout_qubits)
    assert np.allclose(got, want, atol=tolerance(framework))


def test_loss_and_gradient_match_reference(framework, toy):
    X, y = toy
    spec = CircuitSpec(3, 2)
    theta = spec.init_params(2)
    loss, grad = get_model_class(framework, "vqc")(spec).loss_and_grad(X, y.astype(float), theta)
    want = np.zeros_like(theta)
    for idx in np.ndindex(theta.shape):
        d = np.zeros_like(theta)
        d[idx] = 1e-5
        plus, minus = (reference_expectation(X, t, spec.readout_qubits) for t in (theta + d, theta - d))
        want[idx] = (bce(plus, y) - bce(minus, y)) / 2e-5
    assert np.isclose(loss, bce(reference_expectation(X, theta, spec.readout_qubits), y), atol=tolerance(framework))
    assert np.allclose(grad, want, atol=max(1e-6, 10 * tolerance(framework)))


def test_vqc_trains(framework, toy):
    X, y = toy
    model = get_model_class(framework, "vqc")(CircuitSpec(3, 1), TrainConfig(lr=0.2, steps=8)).fit(X, y)
    p = model.predict_proba(X)
    assert len(model.history_) == 8 and model.history_[-1] < model.history_[0]
    assert p.shape == (6, 2) and p.min() >= 0 and p.max() <= 1
    assert set(model.predict(X)) <= {0, 1}


def test_kernel_matches_product_formula(framework, toy):
    X, y = toy
    model = get_model_class(framework, "kernel")(n_qubits=3)
    want = np.prod(np.cos((X[:, None] - X[None, :4]) / 2) ** 2, axis=2)
    assert np.allclose(model.kernel(X, X[:4]), want, atol=tolerance(framework))
    model.fit(X, y)
    assert np.array_equal(model.predict(X), model.svc_.predict(model.kernel(X, X)))


def test_entangled_feature_map_matches_reference(framework, toy):
    X, _ = toy
    spec = CircuitSpec(3, 1, "last", "entangled")
    theta = spec.init_params(3)
    vqc = get_model_class(framework, "vqc")(spec)
    want = reference_expectation(X, theta, spec.readout_qubits, "entangled")
    assert np.allclose(vqc.expectation(X, theta), want, atol=tolerance(framework))
    S = np.array([reference_state(x, [], "entangled").ravel() for x in X])
    kernel = get_model_class(framework, "kernel")(3, "entangled").kernel(X, X)
    assert np.allclose(kernel, np.abs(S.conj() @ S.T) ** 2, atol=tolerance(framework))
    assert not np.allclose(kernel, get_model_class(framework, "kernel")(3).kernel(X, X), atol=1e-2)


def test_readout_first_ignores_later_features():
    spec, X = CircuitSpec(4, 2, "first"), np.full((1, 4), 0.7)
    theta = spec.init_params(0)
    shifted = X + np.array([[0, 0, 0.9, 0.9]])
    for readout, same in (("first", True), ("last", False)):
        q = CircuitSpec(4, 2, readout).readout_qubits
        a, b = (reference_expectation(v, theta, q)[0] for v in (X, shifted))
        assert np.isclose(a, b) == same


def test_adam_minimizes_quadratic():
    adam, x = Adam(lr=0.1), np.array([3.0, -2.0])
    for _ in range(300):
        x = adam.step(x, 2 * x)
    assert np.allclose(x, 0, atol=1e-2)


def test_unknown_names():
    with pytest.raises(ValueError):
        CircuitSpec(readout="middle")
    with pytest.raises(ValueError):
        CircuitSpec(feature_map="zz")
    assert set(FEATURE_MAPS) == {"ry", "entangled"}
    with pytest.raises(ValueError):
        get_model_class("braket", "vqc")
