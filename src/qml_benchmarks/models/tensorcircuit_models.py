"""VQC i kernel fidelity w TensorCircuit-NG (backend TensorFlow).

Trzeci framework na Windows, gdzie TensorFlow Quantum nie ma paczek.
Gradient: autodiff TensorFlow, próbki przez vmap, całość kompilowana przez tf.function.
AutoGraph jest wyłączony: przepisywał kod biblioteki i zajmował większość czasu kompilacji,
a obwód nie ma sterowania zależnego od danych.
"""

from functools import lru_cache

import numpy as np
import tensorcircuit as tc
import tensorflow as tf

from ..spec import EPS
from .base import BaseKernelSVC, BaseVQC, fidelity

K = tc.set_backend("tensorflow")
tc.set_dtype("complex128")


def compile_graph(fn):
    return tf.function(fn, autograph=False)


def feature_map(x, n_qubits, kind="ry"):
    c = tc.Circuit(n_qubits)
    for i in range(n_qubits):
        c.ry(i, theta=x[i])
    if kind == "entangled":
        for i in range(n_qubits - 1):
            c.cnot(i, i + 1)
        for i in range(n_qubits - 1):
            c.rz(i + 1, theta=x[i] * x[i + 1] / np.pi)
    return c


@lru_cache(maxsize=None)
def compiled_vqc(spec):
    """Skompilowane <Z> oraz strata z gradientem, wspólne dla modeli o tej samej specyfikacji."""

    def circuit(x, theta):
        c = feature_map(x, spec.n_qubits, spec.feature_map)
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

    return compile_graph(batched), compile_graph(K.value_and_grad(loss, argnums=0))


@lru_cache(maxsize=None)
def compiled_states(n_qubits, kind):
    return compile_graph(K.vmap(lambda x: feature_map(x, n_qubits, kind).state(), vectorized_argnums=0))


class TensorCircuitVQC(BaseVQC):
    def _build(self):
        self._expectation, self._loss_and_grad = compiled_vqc(self.spec)

    def expectation(self, X, theta):
        return self._expectation(tf.constant(X), tf.constant(theta)).numpy()

    def loss_and_grad(self, X, y, theta):
        loss, grad = self._loss_and_grad(tf.constant(theta), tf.constant(X), tf.constant(y))
        return loss.numpy(), grad.numpy()


class TensorCircuitKernelSVC(BaseKernelSVC):
    def _build(self):
        self._states = compiled_states(self.n_qubits, self.feature_map)

    def kernel(self, A, B):
        return fidelity(self._states(tf.constant(A)).numpy(), self._states(tf.constant(B)).numpy())
