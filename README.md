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

Eksperymenty:
- **A**: test poprawności na `make_moons` (2 kubity), ten sam VQC w każdym frameworku.
- **B**: diagnoza raka piersi: VQC i kwantowy kernel fidelity vs regresja logistyczna / SVM RBF,
  z przeglądem rozmiaru zbioru treningowego (20–pełny), liczby kubitów (4/6/8), warstw VQC (1/2/4) i kilku seedów.
- **C** (opcjonalnie): szum pomiarowy (shots) vs dokładna symulacja wektora stanu.

Metryki: accuracy, F1, ROC-AUC, czas treningu i inferencji, zbieżność, rozmiar obwodu.

## Wyniki

Breast Cancer, 4 cechy PCA = 4 kubity, średnia accuracy na teście z 10 seedów:

| Model | 20 próbek uczących | 426 próbek uczących |
|---|---|---|
| Regresja logistyczna | 0,917 | 0,959 |
| SVM RBF | 0,901 | 0,952 |
| Kernel kwantowy + SVM | 0,902 | 0,958 |
| VQC, 4 warstwy | 0,902 | 0,906 |

Frameworki dają te same liczby (różnice ok. 1e-16), ale różnią się czasem (8 kubitów, 2 warstwy):

| | Qiskit ML | PennyLane | TensorCircuit-NG |
|---|---|---|---|
| Krok uczenia VQC, 20 próbek | 5,4 s | 58 ms | 2 ms (+ ok. 6 s kompilacji) |
| Kernel + SVM, 426 próbek | 2,0 s | 82 ms | 15 ms |

- Kernel kwantowy dorównuje SVM RBF, VQC jest słabszy od modeli klasycznych. Eksperymenty nie wskazują na przewagę kwantową.
- Czas Qiskita dotyczy `EstimatorQNN` z domyślnym gradientem parameter-shift.
- Moduł TFQ czeka na uruchomienie w CI (Linux).

Pełne wnioski i ograniczenia: `notebooks/06_podsumowanie.ipynb`.

## Notebooki

| Plik | Zawartość |
|---|---|
| `00_setup_demo` | demo środowiska (starszy odczyt ⟨Z₀⟩, zob. 02) |
| `01_dane_i_baseline` | pipeline danych, modele klasyczne |
| `02_vqc_zgodnosc_i_odczyt` | zgodność frameworków, wybór odczytu, czas kroku |
| `03_eksperyment_a_moons` | Eksperyment A |
| `04_eksperyment_b_wyniki` | Eksperyment B: jakość i czas |
| `05_rozszerzenia_mapa_i_shots` | mapa splątująca, Eksperyment C (shots), skalowanie |
| `06_podsumowanie` | zestawienie i odpowiedzi na pytania projektu |

## Struktura

```text
src/qml_benchmarks/     data.py, baselines.py, metrics.py, spec.py, run_experiment.py, code_stats.py
src/qml_benchmarks/models/   base.py i po jednym module na framework
notebooks/              wyniki, wykresy i wnioski
samples/                smoke testy dla każdego frameworka
tests/                  pytest
experiments/configs/    konfiguracje eksperymentów (JSON)
results/                wyniki CSV (poza repozytorium)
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

Eksperymenty (CSV trafia do `results/`, przerwany przebieg można wznowić tym samym poleceniem):

```bash
python -m qml_benchmarks.run_experiment experiments/configs/smoke.json
python -m qml_benchmarks.run_experiment experiments/configs/quality.json --shard 0/2   # druga część: --shard 1/2
python -m qml_benchmarks.run_experiment experiments/configs/entangled.json
python -m qml_benchmarks.run_experiment experiments/configs/timing_vqc.json             # bez innych obliczeń w tle
python -m qml_benchmarks.run_experiment experiments/configs/timing_kernel.json
```

Notebooki 04–06 czytają te pliki, więc wymagają wcześniejszego uruchomienia sweepów.
