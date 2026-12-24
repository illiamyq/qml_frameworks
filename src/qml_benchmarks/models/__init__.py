"""Modele QML dla poszczególnych frameworków.

VQC: fit / predict / predict_proba. Kernel SVM: fit / predict / decision_function.
Frameworki są importowane dopiero przy użyciu, bo TFQ działa w osobnym środowisku.
"""

from importlib import import_module

_MODELS = {
    ("qiskit", "vqc"): ("qiskit_models", "QiskitVQC"),
    ("qiskit", "kernel"): ("qiskit_models", "QiskitKernelSVC"),
    ("pennylane", "vqc"): ("pennylane_models", "PennyLaneVQC"),
    ("pennylane", "kernel"): ("pennylane_models", "PennyLaneKernelSVC"),
    ("tensorcircuit", "vqc"): ("tensorcircuit_models", "TensorCircuitVQC"),
    ("tensorcircuit", "kernel"): ("tensorcircuit_models", "TensorCircuitKernelSVC"),
    ("tfq", "vqc"): ("tfq_models", "TFQVQC"),
    ("tfq", "kernel"): ("tfq_models", "TFQKernelSVC"),
}


def get_model_class(framework, model):
    """Zwraca klasę modelu, np. get_model_class("pennylane", "vqc")."""
    if (framework, model) not in _MODELS:
        raise ValueError(f"Nieznany model: {framework}/{model}, dostępne: {sorted(_MODELS)}")
    module, name = _MODELS[framework, model]
    return getattr(import_module(f".{module}", __name__), name)
