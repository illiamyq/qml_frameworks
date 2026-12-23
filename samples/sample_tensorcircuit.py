"""Smoke test: 2-kubitowy obwód Bella w TensorCircuit-NG (backend TensorFlow)."""
import tensorcircuit as tc
import tensorflow as tf

print("TensorCircuit-NG:", tc.__version__, "| TensorFlow:", tf.__version__)
tc.set_backend("tensorflow")

c = tc.Circuit(2)
c.h(0)
c.cnot(0, 1)
print("<Z0>    =", float(tc.backend.real(c.expectation_ps(z=[0]))))
print("<Z0 Z1> =", float(tc.backend.real(c.expectation_ps(z=[0, 1]))))
