"""VQC i kernel fidelity w PennyLane.

Gradient: backpropagation przez symulator default.qubit (autograd), próbki przez broadcasting.
"""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from ..spec import EPS
from .base import BaseKernelSVC, BaseVQC, fidelity


def feature_map(X, n_qubits, kind="ry"):
    for i in range(n_qubits):
        qml.RY(X[:, i], wires=i)
    if kind == "entangled":
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        for i in range(n_qubits - 1):
            qml.RZ(X[:, i] * X[:, i + 1] / np.pi, wires=i + 1)


class PennyLaneVQC(BaseVQC):
    def _build(self):
        spec = self.spec

        @qml.qnode(qml.device("default.qubit", wires=spec.n_qubits), diff_method="backprop")
        def circuit(X, theta):
            feature_map(X, spec.n_qubits, spec.feature_map)
            for layer in range(spec.n_layers):
                for i in range(spec.n_qubits):
                    qml.RY(theta[layer, i, 0], wires=i)
                    qml.RZ(theta[layer, i, 1], wires=i)
                for i in range(spec.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            return [qml.expval(qml.PauliZ(q)) for q in spec.readout_qubits]

        def expectation(X, theta):
            return pnp.mean(pnp.stack(circuit(X, theta)), axis=0)

        def loss(theta, X, y):
            p = pnp.clip((1 - expectation(X, theta)) / 2, EPS, 1 - EPS)
            return -pnp.mean(y * pnp.log(p) + (1 - y) * pnp.log(1 - p))

        self._expectation = expectation
        self._grad = qml.grad(loss, argnums=0)

    def expectation(self, X, theta):
        return self._expectation(X, theta)

    def loss_and_grad(self, X, y, theta):
        grad = self._grad(pnp.array(theta, requires_grad=True), X, y)
        return self._grad.forward, grad


class PennyLaneKernelSVC(BaseKernelSVC):
    def _build(self):
        n, kind = self.n_qubits, self.feature_map

        @qml.qnode(qml.device("default.qubit", wires=n))
        def state(X):
            feature_map(X, n, kind)
            return qml.state()

        self._state = state

    def kernel(self, A, B):
        return fidelity(self._state(A), self._state(B))
