import json

import pytest

from qml_benchmarks.run_experiment import KEY, ROOT, expand, load_results, run_config, shard

CONFIGS = ROOT / "experiments" / "configs"


@pytest.fixture
def config():
    return json.loads((CONFIGS / "smoke.json").read_text(encoding="utf-8"))


def test_expand_and_shards_cover_grid(config):
    config = {**config, "n_layers": [1, 2], "train_size": [20, 50]}
    runs = expand(config)
    assert len(runs) == (1 + 2 + 1) * 2 * 2
    keys = [tuple(r[k] for k in KEY) for r in runs]
    parts = [[tuple(r[k] for k in KEY) for r in shard(runs, i, 3)] for i in range(3)]
    assert sorted(sum(parts, []), key=str) == sorted(keys, key=str)


def test_run_config_writes_and_resumes(config, tmp_path):
    path = run_config(config, results_dir=tmp_path)
    before = path.read_text()
    run_config(config, results_dir=tmp_path)
    assert path.read_text() == before
    df = load_results("smoke", tmp_path)
    assert len(df) == len(expand(config))
    assert df["accuracy"].between(0, 1).all() and df["warmup_time_s"].ge(0).all()
    assert df.loc[df.model == "vqc", "final_loss"].notna().all()


def test_all_configs_expand():
    for path in CONFIGS.glob("*.json"):
        assert expand(json.loads(path.read_text(encoding="utf-8")))
