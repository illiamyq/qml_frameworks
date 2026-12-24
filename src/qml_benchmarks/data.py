"""Pipeline danych dla eksperymentu Breast Cancer, niezależny od frameworka.

Kroki: stratyfikowany podział train/test -> StandardScaler -> PCA(n_qubits)
-> MinMaxScaler do [0, pi]. Wszystkie transformacje są dopasowane tylko na train.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

FEATURE_RANGE = (0.0, np.pi)


@dataclass
class PreparedData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    pca: PCA | None
    feature_names: list
    target_names: list


def load_raw():
    """Zwraca surowe dane jako (X, y, feature_names, target_names).

    Etykiety jak w scikit-learn: 0 = malignant, 1 = benign.
    """
    ds = load_breast_cancer()
    return ds.data, ds.target, list(ds.feature_names), list(ds.target_names)


def prepare_data(n_qubits=4, test_size=0.25, train_size=None, seed=42):
    """Podział, standaryzacja, PCA do `n_qubits` składowych, skalowanie do [0, pi].

    train_size: opcjonalna liczba próbek treningowych, losowana ze stratyfikacją
    z części treningowej. Dla ustalonego seeda zbiór testowy zawiera te same próbki
    niezależnie od train_size; zmiana seeda zmienia zarówno podział, jak i podpróbkę.
    """
    X, y, feature_names, target_names = load_raw()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    if train_size is not None and train_size < len(y_train):
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=train_size, stratify=y_train, random_state=seed
        )

    scaler = StandardScaler().fit(X_train)
    pca = PCA(n_components=n_qubits, random_state=seed).fit(scaler.transform(X_train))
    minmax = MinMaxScaler(feature_range=FEATURE_RANGE).fit(
        pca.transform(scaler.transform(X_train))
    )

    def transform(A):
        out = minmax.transform(pca.transform(scaler.transform(A)))
        return np.clip(out, *FEATURE_RANGE)

    return PreparedData(
        X_train=transform(X_train),
        X_test=transform(X_test),
        y_train=y_train,
        y_test=y_test,
        pca=pca,
        feature_names=feature_names,
        target_names=target_names,
    )


def prepare_moons(train_size=100, test_size=200, noise=0.15, seed=42):
    """Syntetyczny zbiór make_moons (2 cechy) przeskalowany do [0, pi]; Eksperyment A."""
    X, y = make_moons(n_samples=train_size + test_size, noise=noise, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, stratify=y, random_state=seed
    )
    minmax = MinMaxScaler(feature_range=FEATURE_RANGE).fit(X_train)
    return PreparedData(
        X_train=np.clip(minmax.transform(X_train), *FEATURE_RANGE),
        X_test=np.clip(minmax.transform(X_test), *FEATURE_RANGE),
        y_train=y_train,
        y_test=y_test,
        pca=None,
        feature_names=["x0", "x1"],
        target_names=["moon 0", "moon 1"],
    )
