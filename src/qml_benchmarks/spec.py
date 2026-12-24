"""Wspólna specyfikacja obwodu i treningu, identyczna we wszystkich frameworkach.

Mapa cech `ry`: RY(x_i) na kubicie i. Mapa `entangled`: dodatkowo drabinka CNOT
i RZ(x_i * x_{i+1} / pi) na kubicie i+1.
Obwód: mapa cech, potem n_layers warstw [RY, RZ na każdym kubicie +
drabinka CNOT 0->1->...->n-1]. Parametry w kolejności (warstwa, kubit, [RY, RZ]).
Wyjście: średnia <Z> po kubitach odczytu, p(klasa 1) = (1 - <Z>) / 2.
Strata: BCE, optymalizator: Adam na pełnym zbiorze.
"""

from dataclasses import dataclass

import numpy as np

EPS = 1e-7
READOUTS = ("first", "last", "mean")
FEATURE_MAPS = ("ry", "entangled")


def check_feature_map(name):
    if name not in FEATURE_MAPS:
        raise ValueError(f"Nieznana mapa cech: {name!r}, dostępne: {FEATURE_MAPS}")


@dataclass(frozen=True)
class CircuitSpec:
    n_qubits: int = 4
    n_layers: int = 2
    readout: str = "last"
    feature_map: str = "ry"

    def __post_init__(self):
        if self.readout not in READOUTS:
            raise ValueError(f"Nieznany odczyt: {self.readout!r}, dostępne: {READOUTS}")
        check_feature_map(self.feature_map)

    @property
    def shape(self):
        return (self.n_layers, self.n_qubits, 2)

    @property
    def n_params(self):
        return int(np.prod(self.shape))

    @property
    def readout_qubits(self):
        return {
            "first": [0],
            "last": [self.n_qubits - 1],
            "mean": list(range(self.n_qubits)),
        }[self.readout]

    def init_params(self, seed):
        """Parametry startowe z U(0, 2pi), zależne tylko od seeda i kształtu."""
        return np.random.default_rng(seed).uniform(0, 2 * np.pi, self.shape)


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 0.1
    steps: int = 100


class Adam:
    """Adam w NumPy, wspólny dla wszystkich frameworków."""

    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = 0.0
        self.t = 0

    def step(self, theta, grad):
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad**2
        m_hat = self.m / (1 - self.beta1**self.t)
        v_hat = self.v / (1 - self.beta2**self.t)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
