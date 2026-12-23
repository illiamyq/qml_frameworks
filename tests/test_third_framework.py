import numpy as np
import pytest


def test_tensorcircuit_bell_state():
    tc = pytest.importorskip("tensorcircuit")
    tc.set_backend("tensorflow")
    c = tc.Circuit(2)
    c.h(0)
    c.cnot(0, 1)
    assert np.isclose(float(np.real(c.expectation_ps(z=[0]))), 0.0, atol=1e-6)
    assert np.isclose(float(np.real(c.expectation_ps(z=[0, 1]))), 1.0, atol=1e-6)


def test_tfq_expectation():
    # TFQ działa tylko na Linuksie (osobny venv, requirements-tfq.txt); gdzie indziej pomijany.
    tfq = pytest.importorskip("tensorflow_quantum")
    import cirq

    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.CNOT(q[0], q[1]))
    exp = tfq.layers.Expectation()(circuit, operators=[cirq.Z(q[0]) * cirq.Z(q[1])])
    assert np.isclose(exp.numpy()[0, 0], 1.0, atol=1e-5)
