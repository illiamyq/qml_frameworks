"""Prosta miara złożoności implementacji: linie kodu i importy modułów z modelami.

Użycie: python -m qml_benchmarks.code_stats
"""

import ast
from pathlib import Path

MODULES = {
    "qiskit": "qiskit_models.py",
    "pennylane": "pennylane_models.py",
    "tensorcircuit": "tensorcircuit_models.py",
    "tfq": "tfq_models.py",
}


def code_lines(source):
    """Numery linii z kodem, bez pustych, komentarzy i docstringów."""
    tree = ast.parse(source)
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node):
            skip.update(range(node.body[0].lineno, node.body[0].end_lineno + 1))
    return {
        i for i, line in enumerate(source.splitlines(), 1)
        if line.strip() and not line.strip().startswith("#") and i not in skip
    }


def code_stats(source):
    """Liczba linii kodu: całość, klasa VQC, klasa kernela, importy, reszta (funkcje pomocnicze)."""
    lines = code_lines(source)
    stats = {"total": len(lines), "vqc": 0, "kernel": 0, "imports": 0}
    for node in ast.parse(source).body:
        size = len(lines & set(range(node.lineno, node.end_lineno + 1)))
        if isinstance(node, ast.ClassDef):
            stats["vqc" if node.name.endswith("VQC") else "kernel"] += size
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            stats["imports"] += size
    stats["helpers"] = stats["total"] - stats["vqc"] - stats["kernel"] - stats["imports"]
    return stats


def all_stats():
    folder = Path(__file__).parent / "models"
    return {name: code_stats((folder / f).read_text(encoding="utf-8")) for name, f in MODULES.items()}


if __name__ == "__main__":
    for framework, stats in all_stats().items():
        print(framework, stats)
