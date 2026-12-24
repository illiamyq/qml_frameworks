"""Runner eksperymentów: konfiguracja JSON -> siatka przebiegów -> wiersze CSV w results/.

Użycie:
    python -m qml_benchmarks.run_experiment experiments/configs/smoke.json
    python -m qml_benchmarks.run_experiment experiments/configs/quality.json --shard 0/3

Przerwany przebieg można wznowić: gotowe konfiguracje są pomijane.
"""

import argparse
import json
import os
import time
from importlib.metadata import version
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {
    "qiskit": "qiskit-machine-learning",
    "pennylane": "pennylane",
    "tensorcircuit": "tensorcircuit-ng",
    "tfq": "tensorflow-quantum",
    "sklearn": "scikit-learn",
}
KEY = ["dataset", "framework", "model", "n_qubits", "n_layers", "train_size", "seed"]


def expand(config):
    """Rozwija konfigurację w listę przebiegów; n_layers = 0 dla modeli bez ansatzu."""
    runs = []
    for framework, model in config["models"]:
        vqc = model == "vqc"
        layers = config.get("n_layers", [2]) if vqc else [0]
        for q, n, depth, seed in product(
            config["n_qubits"], config["train_size"], layers, config["seeds"]
        ):
            runs.append({
                "dataset": config.get("dataset", "breast_cancer"),
                "framework": framework, "model": model, "n_qubits": q, "n_layers": depth,
                "train_size": n, "seed": seed,
                "steps": config.get("steps", 100) if vqc else 0,
                "lr": config.get("lr", 0.1) if vqc else 0.0,
                "readout": config.get("readout", "last") if vqc else "",
                "feature_map": config.get("feature_map", "ry"),
            })
    return runs


def shard(runs, index, count):
    """Dzieli przebiegi na części; seedy jednej konfiguracji trafiają do tej samej części."""
    groups = sorted({tuple(r[k] for k in KEY[:-1]) for r in runs}, key=str)
    mine = set(groups[index::count])
    return [r for r in runs if tuple(r[k] for k in KEY[:-1]) in mine]


def load_data(run):
    from .data import prepare_data, prepare_moons

    if run["dataset"] == "moons":
        return prepare_moons(train_size=run["train_size"], seed=run["seed"])
    return prepare_data(run["n_qubits"], train_size=run["train_size"], seed=run["seed"])


def build_model(run):
    from .baselines import make_baseline
    from .models import get_model_class
    from .spec import CircuitSpec, TrainConfig

    if run["framework"] == "sklearn":
        return make_baseline(run["model"], run["seed"])
    cls = get_model_class(run["framework"], run["model"])
    if run["model"] == "kernel":
        return cls(run["n_qubits"], run["feature_map"])
    return cls(
        CircuitSpec(run["n_qubits"], run["n_layers"], run["readout"], run["feature_map"]),
        TrainConfig(run["lr"], run["steps"]),
        run["seed"],
    )


def warm_up(model, data):
    """Pierwsze wywołania poza pomiarem (kompilacja TF, inicjalizacja); zwraca ich czas."""
    start = time.perf_counter()
    if hasattr(model, "loss_and_grad"):
        model.loss_and_grad(data.X_train, data.y_train.astype(float), model.theta_)
        model.expectation(data.X_test, model.theta_)
    elif hasattr(model, "kernel") and callable(model.kernel):
        model.kernel(data.X_train, data.X_train)
        model.kernel(data.X_test, data.X_train)
    return time.perf_counter() - start


def run_one(run):
    """Wykonuje jeden przebieg i zwraca wiersz wyników."""
    from .metrics import evaluate

    data = load_data(run)
    model = build_model(run)
    warmup = warm_up(model, data)
    result = evaluate(model, data)
    history = getattr(model, "history_", None)
    return {
        **run, **result, "warmup_time_s": warmup,
        "final_loss": history[-1] if history else None,
        "version": version(PACKAGES[run["framework"]]),
    }


def load_results(name, results_dir=ROOT / "results"):
    """Wczytuje wyniki eksperymentu ze wszystkich części."""
    import pandas as pd

    files = sorted(Path(results_dir).glob(f"{name}.part*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def run_config(config, index=0, count=1, results_dir=ROOT / "results"):
    import pandas as pd

    path = Path(results_dir) / f"{config['name']}.part{index}.csv"
    done = set()
    if path.exists():
        done = set(pd.read_csv(path)[KEY].itertuples(index=False, name=None))
    todo = [r for r in shard(expand(config), index, count) if tuple(r[k] for k in KEY) not in done]
    for i, run in enumerate(todo, 1):
        row = run_one(run)
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
        label = " ".join(str(run[k]) for k in KEY)
        print(f"[{i}/{len(todo)}] {label}: acc={row['accuracy']:.3f} fit={row['fit_time_s']:.2f}s", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--shard", default="0/1", help="część/liczba części, np. 0/3")
    parser.add_argument("--threads", type=int, default=4, help="stała liczba wątków")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[name] = str(args.threads)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    index, count = map(int, args.shard.split("/"))
    run_config(json.loads(args.config.read_text(encoding="utf-8")), index, count)


if __name__ == "__main__":
    main()
