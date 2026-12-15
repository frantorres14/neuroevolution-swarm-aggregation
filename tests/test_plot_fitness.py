"""Prueba del script de gráficas."""

import importlib.util
from pathlib import Path

from swarm import config
from swarm.storage import RunStorage

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_fitness.py"


def load_script():
    spec = importlib.util.spec_from_file_location("plot_fitness", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plot_is_saved_in_run_folder(short_run):
    storage = RunStorage.create(config.RESULTS_DIR, config.as_dict(), seed=1)
    for generation, values in enumerate(([1.0, 2.0], [1.5, 3.0], [2.0, 3.5])):
        storage.save_generation_fitness(generation, values)

    output = load_script().main([])
    assert output == storage.path / "fitness.png"
    assert output.stat().st_size > 0
