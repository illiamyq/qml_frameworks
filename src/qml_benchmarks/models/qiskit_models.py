"""VQC i kernel fidelity w Qiskit Machine Learning.

Gradient: parameter-shift (domyślny w EstimatorQNN), osobna ewaluacja dla każdej próbki.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from qiskit_machine_learning.neural_networks import EstimatorQNN

from ..spec import EPS
from .base import BaseKernelSVC, BaseVQC


def feature_map(n_qubits, kind="ry"):
    x = ParameterVector("x", n_qubits)
    qc = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.ry(x[i], i)
    if kind == "entangled":
        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)
        for i in range(n_qubits - 1):
            qc.rz(x[i] * x[i + 1] / np.pi, i + 1)
    return qc, x


def vqc_circuit(spec):
    qc, x = feature_map(spec.n_qubits, spec.feature_map)
    w = ParameterVector("w", spec.n_params)
    angles = iter(w)
    for _ in range(spec.n_layers):
        for i in range(spec.n_qubits):
            qc.ry(next(angles), i)
            qc.rz(next(angles), i)
        for i in range(spec.n_qubits - 1):
            qc.cx(i, i + 1)
    return qc, x, w


class QiskitVQC(BaseVQC):
    def _build(self):
        qc, x, w = vqc_circuit(self.spec)
        qubits = self.spec.readout_qubits
        observable = SparsePauliOp.from_sparse_list(
            [("Z", [q], 1 / len(qubits)) for q in qubits], num_qubits=self.spec.n_qubits
        )
        self.qnn = EstimatorQNN(
            circuit=qc, observables=observable, input_params=x, weight_params=w, default_precision=0.0
        )

    def expectation(self, X, theta):
        return self.qnn.forward(X, theta.ravel())[:, 0]

    def loss_and_grad(self, X, y, theta):
        p = np.clip((1 - self.expectation(X, theta)) / 2, EPS, 1 - EPS)
        loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        dz = self.qnn.backward(X, theta.ravel())[1][:, 0, :]
        dloss_dz = -0.5 * (p - y) / (p * (1 - p)) / len(y)
        return loss, (dloss_dz @ dz).reshape(theta.shape)


class QiskitKernelSVC(BaseKernelSVC):
    def _build(self):
        qc, _ = feature_map(self.n_qubits, self.feature_map)
        self.qkernel = FidelityStatevectorKernel(feature_map=qc, enforce_psd=False)

    def kernel(self, A, B):
        return self.qkernel.evaluate(A, B)
