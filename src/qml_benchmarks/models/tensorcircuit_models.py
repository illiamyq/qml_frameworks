"""VQC i kernel fidelity w TensorCircuit-NG (backend TensorFlow).

Trzeci framework na Windows, gdzie TensorFlow Quantum nie ma paczek.
Gradient: autodiff TensorFlow, próbki przez vmap, całość kompilowana przez jit (tf.function).
"""

import tensorcircuit as tc
import tensorflow as tf

from ..spec import EPS
from .base import BaseKernelSVC, BaseVQC, fidelity

K = tc.set_backend("tensorflow")
tc.set_dtype("complex128")


def feature_map(x, n_qubits):
    c = tc.Circuit(n_qubits)
    for i in range(n_qubits):
        c.ry(i, theta=x[i])
    return c


class TensorCircuitVQC(BaseVQC):
    def _build(self):
        spec = self.spec

        def circuit(x, theta):
            c = feature_map(x, spec.n_qubits)
            for layer in range(spec.n_layers):
                for i in range(spec.n_qubits):
                    c.ry(i, theta=theta[layer, i, 0])
                    c.rz(i, theta=theta[layer, i, 1])
                for i in range(spec.n_qubits - 1):
                    c.cnot(i, i + 1)
            return K.mean(K.stack([K.real(c.expectation_ps(z=[q])) for q in spec.readout_qubits]))

        batched = K.vmap(circuit, vectorized_argnums=0)

        def loss(theta, X, y):
            p = tf.clip_by_value((1 - batched(X, theta)) / 2, EPS, 1 - EPS)
            return -tf.reduce_mean(y * tf.math.log(p) + (1 - y) * tf.math.log(1 - p))

        self._expectation = K.jit(batched)
        self._loss_and_grad = K.jit(K.value_and_grad(loss, argnums=0))

    def expectation(self, X, theta):
        return self._expectation(tf.constant(X), tf.constant(theta)).numpy()

    def loss_and_grad(self, X, y, theta):
        loss, grad = self._loss_and_grad(tf.constant(theta), tf.constant(X), tf.constant(y))
        return loss.numpy(), grad.numpy()


class TensorCircuitKernelSVC(BaseKernelSVC):
    def _build(self):
        n = self.n_qubits
        self._states = K.jit(K.vmap(lambda x: feature_map(x, n).state(), vectorized_argnums=0))

    def kernel(self, A, B):
        return fidelity(self._states(tf.constant(A)).numpy(), self._states(tf.constant(B)).numpy())
