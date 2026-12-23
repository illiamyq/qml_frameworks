"""Smoke test: 2-kubitowy obwód Bella w TensorFlow Quantum (tylko Linux, zob. requirements-tfq.txt)."""
import cirq
import tensorflow as tf
import tensorflow_quantum as tfq

print("TFQ:", tfq.__version__, "| TensorFlow:", tf.__version__, "| Cirq:", cirq.__version__)

q = cirq.LineQubit.range(2)
circuit = cirq.Circuit(cirq.H(q[0]), cirq.CNOT(q[0], q[1]))
ops = [cirq.Z(q[0]), cirq.Z(q[0]) * cirq.Z(q[1])]
print("<Z0>, <Z0 Z1> =", tfq.layers.Expectation()(circuit, operators=ops).numpy()[0])
