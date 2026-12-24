"""Klasyczne baseline'y: regresja logistyczna, SVM RBF i mały MLP.

Modele mają interfejs scikit-learn (fit / predict). LogReg i MLP udostępniają też
predict_proba, a SVM decision_function: kalibracja Platta zmieniałaby predykcje
i czas treningu, a do ROC-AUC wystarcza margines.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

BASELINES = ("logreg", "svm_rbf", "mlp")


def make_baseline(name, seed=42):
    """Zwraca nowy, niewytrenowany model o nazwie z BASELINES."""
    if name == "logreg":
        return LogisticRegression(max_iter=1000)
    if name == "svm_rbf":
        return SVC(kernel="rbf")
    if name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(8,), solver="lbfgs", max_iter=2000, random_state=seed
        )
    raise ValueError(f"Nieznany baseline: {name!r}, dostępne: {BASELINES}")
