"""VQC i kernel fidelity w TensorFlow Quantum. Tylko Linux (osobny venv, zob. requirements-tfq.txt).

Dane i parametry są symbolami sympy podstawianymi przy każdym wywołaniu.
Iloczyny cech są osobnymi symbolami, bo TFQ przyjmuje w bramkach tylko symbol razy liczba.
Gradient: metoda adjoint; TFQ liczy w pojedynczej precyzji (complex64).
"""

import cirq
import numpy as np
import sympy
import tensorflow as tf
import tensorflow_quantum as tfq

from ..spec import EPS
from .base import BaseKernelSVC, BaseVQC, fidelity


def feature_map(n_qubits, kind="ry"):
    qubits = cirq.LineQubit.range(n_qubits)
    x = sympy.symbols(f"x0:{n_qubits}")
    circuit = cirq.Circuit(cirq.ry(x[i])(q) for i, q in enumerate(qubits))
    if kind == "entangled":
        products = sympy.symbols(f"xx0:{n_qubits - 1}")
        circuit += [cirq.CNOT(a, b) for a, b in zip(qubits, qubits[1:])]
        circuit += [cirq.rz(p)(q) for p, q in zip(products, qubits[1:])]
        x = (*x, *products)
    return circuit, qubits, x


def feature_values(X, kind):
    """Wartości symboli mapy cech: cechy i, dla mapy `entangled`, przeskalowane iloczyny."""
    X = np.asarray(X)
    if kind == "entangled":
        X = np.hstack([X, X[:, :-1] * X[:, 1:] / np.pi])
    return tf.constant(X, tf.float32)


def vqc_circuit(spec):
    circuit, qubits, x = feature_map(spec.n_qubits, spec.feature_map)
    w = sympy.symbols(f"w0:{spec.n_params}")
    angles = iter(w)
    for _ in range(spec.n_layers):
        for q in qubits:
            circuit += [cirq.ry(next(angles))(q), cirq.rz(next(angles))(q)]
        circuit += [cirq.CNOT(a, b) for a, b in zip(qubits, qubits[1:])]
    return circuit, qubits, x, w


class TFQVQC(BaseVQC):
    def _build(self):
        circuit, qubits, x, w = vqc_circuit(self.spec)
        targets = self.spec.readout_qubits
        self._circuit = tfq.convert_to_tensor([circuit])
        self._symbols = [str(s) for s in (*x, *w)]
        self._observables = [cirq.Z(qubits[q]) for q in targets]
        self._layer = tfq.layers.Expectation(
            backend="noiseless", differentiator=tfq.differentiators.Adjoint()
        )

    def _expectation(self, X, theta):
        n = tf.shape(X)[0]
        weights = tf.tile(tf.reshape(theta, (1, -1)), (n, 1))
        out = self._layer(
            tf.repeat(self._circuit, n),
            symbol_names=self._symbols,
            symbol_values=tf.concat([X, weights], axis=1),
            operators=self._observables,
        )
        return tf.reduce_mean(out, axis=1)

    def expectation(self, X, theta):
        return self._expectation(
            feature_values(X, self.spec.feature_map), tf.constant(theta, tf.float32)
        ).numpy()

    def loss_and_grad(self, X, y, theta):
        theta = tf.constant(theta, tf.float32)
        y = tf.constant(y, tf.float32)
        X = feature_values(X, self.spec.feature_map)
        with tf.GradientTape() as tape:
            tape.watch(theta)
            p = (1 - self._expectation(X, theta)) / 2
            p = tf.clip_by_value(p, EPS, 1 - EPS)
            loss = -tf.reduce_mean(y * tf.math.log(p) + (1 - y) * tf.math.log(1 - p))
        return loss.numpy(), tape.gradient(loss, theta).numpy().astype(np.float64)


class TFQKernelSVC(BaseKernelSVC):
    def _build(self):
        circuit, _, x = feature_map(self.n_qubits, self.feature_map)
        self._circuit = tfq.convert_to_tensor([circuit])
        self._symbols = [str(s) for s in x]
        self._layer = tfq.layers.State()

    def _states(self, X):
        out = self._layer(
            tf.repeat(self._circuit, len(X)),
            symbol_names=self._symbols,
            symbol_values=feature_values(X, self.feature_map),
        )
        return out.to_tensor().numpy()

    def kernel(self, A, B):
        return fidelity(self._states(A), self._states(B))
