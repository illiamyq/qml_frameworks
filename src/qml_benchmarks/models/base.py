"""Wspólne klasy bazowe: pętla treningowa VQC i SVM z kernelem kwantowym."""

import numpy as np
from sklearn.svm import SVC

from ..spec import Adam, CircuitSpec, TrainConfig, check_feature_map


class BaseVQC:
    """Framework dostarcza `expectation` oraz `loss_and_grad`, reszta jest wspólna."""

    def __init__(self, spec=CircuitSpec(), train=TrainConfig(), seed=42):
        self.spec, self.train, self.seed = spec, train, seed
        self.theta_ = spec.init_params(seed)
        self._build()

    @property
    def n_params(self):
        return self.spec.n_params

    def _build(self):
        raise NotImplementedError

    def expectation(self, X, theta):
        """Zwraca <Z> dla każdej próbki, kształt (N,)."""
        raise NotImplementedError

    def loss_and_grad(self, X, y, theta):
        """Zwraca (BCE, gradient o kształcie theta)."""
        raise NotImplementedError

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        theta, adam = self.spec.init_params(self.seed), Adam(self.train.lr)
        self.history_ = []
        for _ in range(self.train.steps):
            loss, grad = self.loss_and_grad(X, y, theta)
            self.history_.append(float(loss))
            theta = adam.step(theta, np.asarray(grad))
        self.theta_ = theta
        return self

    def predict_proba(self, X):
        z = np.asarray(self.expectation(np.asarray(X, dtype=float), self.theta_))
        p = np.clip((1 - z) / 2, 0.0, 1.0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


class BaseKernelSVC:
    """SVM na kernelu fidelity k(a, b) = |<psi(a)|psi(b)>|^2; framework dostarcza `kernel`."""

    def __init__(self, n_qubits=4, feature_map="ry", C=1.0):
        check_feature_map(feature_map)
        self.n_qubits, self.feature_map, self.C = n_qubits, feature_map, C
        self._build()

    def _build(self):
        raise NotImplementedError

    def kernel(self, A, B):
        """Zwraca macierz kernela o kształcie (len(A), len(B))."""
        raise NotImplementedError

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.svc_ = SVC(kernel="precomputed", C=self.C)
        self.svc_.fit(self.kernel(self.X_train_, self.X_train_), y)
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(self.kernel(np.asarray(X, dtype=float), self.X_train_))

    def predict(self, X):
        return self.svc_.classes_[(self.decision_function(X) > 0).astype(int)]


def fidelity(A, B):
    """|<a|b>|^2 dla wierszy macierzy stanów A i B."""
    return np.abs(np.asarray(A).conj() @ np.asarray(B).T) ** 2
