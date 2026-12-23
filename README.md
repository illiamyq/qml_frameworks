# Benchmark frameworków QML

Projekt semestralny (Advanced Quantum Computing Techniques): te same modele kwantowego
uczenia maszynowego są implementowane w trzech frameworkach i porównywane na tym samym
zadaniu, wyłącznie na lokalnych symulatorach.

## Frameworki

| Framework | Rola | Środowisko |
|---|---|---|
| Qiskit Machine Learning (IBM) | framework 1 | główny `.venv` |
| PennyLane (Xanadu) | framework 2 | główny `.venv` |
| TensorCircuit-NG (backend TensorFlow) | framework 3, lokalnie | główny `.venv` |
| TensorFlow Quantum (Google, Cirq) | framework 3, tylko Linux | osobny `.venv-tfq` |

Dlaczego TensorCircuit-NG: TensorFlow Quantum 0.7.6 ma paczki tylko dla Linux x86_64
(Python 3.10–3.12). Przypina `tensorflow 2.18`, `cirq 1.5`, `sympy 1.14` i
`contourpy<=1.3.2`, co koliduje z głównym środowiskiem (TensorFlow 2.22, contourpy 1.4
wymagany przez matplotlib). Dlatego TFQ ma osobny plik wymagań i osobny job w CI.
Na co dzień trzecim frameworkiem (działającym na Windows) jest TensorCircuit-NG.
Sam problem z instalacją jest wynikiem porównania frameworków.

## Zadanie i zbiór danych

Breast Cancer Wisconsin (Diagnostic), `sklearn.datasets.load_breast_cancer`:
569 próbek, 30 cech, etykieta binarna. Pipeline (`src/qml_benchmarks/data.py`):
podział stratyfikowany → standaryzacja → PCA do `n_qubits` składowych → skalowanie do `[0, π]`.

Planowane eksperymenty:
- **A**: test poprawności na `make_moons` (2 kubity), ten sam VQC w każdym frameworku.
- **B**: diagnoza raka piersi: VQC i kwantowy kernel fidelity vs regresja logistyczna / SVM RBF,
  z przeglądem rozmiaru zbioru treningowego (20–pełny), liczby kubitów (4/6/8), warstw VQC (1/2/4) i kilku seedów.
- **C** (opcjonalnie): szum pomiarowy (shots) vs dokładna symulacja wektora stanu.

Metryki: accuracy, F1, ROC-AUC, czas treningu i inferencji, zbieżność, rozmiar obwodu.

## Struktura

```text
src/qml_benchmarks/     data.py, baselines.py, metrics.py, run_experiment.py, models/
notebooks/              notebooki demonstracyjne
samples/                smoke testy dla każdego frameworka
tests/                  pytest
experiments/configs/    konfiguracje eksperymentów
results/                wyniki CSV + PNG
```

## Instalacja

Główne środowisko (Windows / Linux / macOS, Python 3.12):

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt    # dokładny snapshot: requirements-lock.txt
pip install -e .
```

TensorFlow Quantum (tylko Linux lub WSL, osobne środowisko):

```bash
python3.12 -m venv .venv-tfq
.venv-tfq/bin/pip install -r requirements-tfq.txt
.venv-tfq/bin/python samples/sample_tfq.py
```

## Uruchamianie

```bash
python -m pytest -q                                # testy (test TFQ pomijany poza .venv-tfq)
python samples/sample.py                           # smoke test Qiskit + PennyLane
python samples/sample_tensorcircuit.py             # smoke test TensorCircuit-NG
```
