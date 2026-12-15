"""Fixtures compartidas de las pruebas."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from swarm import config
from tests import fake_controller

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rng():
    """Generador aleatorio con semilla fija."""
    return np.random.default_rng(1234)


@pytest.fixture
def load_controller(monkeypatch):
    """Importa un controlador de Webots usando el módulo ``controller`` falso.

    Returns:
        Callable[[str], module]: Recibe el nombre de la carpeta del controlador.
    """
    monkeypatch.setitem(sys.modules, "controller", fake_controller)

    def load(name):
        path = PROJECT_ROOT / "controllers" / name / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"test_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.fixture
def short_run(monkeypatch, tmp_path):
    """Configura una corrida corta que guarda resultados en una carpeta temporal."""
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "POPULATION_SIZE", 4)
    monkeypatch.setattr(config, "GENERATIONS", 2)
    monkeypatch.setattr(config, "EPISODE_DURATION_MS", 320)
    monkeypatch.setattr(config, "SAMPLE_INTERVAL_MS", 64)
    monkeypatch.setattr(config, "SEED", 7)
    monkeypatch.setattr(config, "RUN_NAME", "prueba")
    monkeypatch.setattr(config, "RESUME_RUN", None)
    monkeypatch.setattr(config, "REPLAY_RUN", None)
    monkeypatch.setattr(config, "REPLAY_EPISODES", 2)
    return config.RESULTS_DIR
