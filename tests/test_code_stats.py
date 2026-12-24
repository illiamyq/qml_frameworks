from qml_benchmarks.code_stats import all_stats, code_stats

SOURCE = '''"""Opis
modułu."""
import os


def helper():
    """Opis."""
    return 1


class MyVQC:
    # komentarz
    x = 1


class MyKernelSVC:
    y = 2
'''


def test_code_stats():
    assert code_stats(SOURCE) == {"total": 7, "vqc": 2, "kernel": 2, "imports": 1, "helpers": 2}


def test_all_modules_counted():
    assert all(s["total"] > 20 for s in all_stats().values())
