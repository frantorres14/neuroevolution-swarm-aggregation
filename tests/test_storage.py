"""Pruebas de las carpetas de resultados."""

import csv

import numpy as np
import pytest

from swarm import config
from swarm.genome import decode_genome, random_genome
from swarm.storage import RunStorage


@pytest.fixture
def storage(tmp_path):
    return RunStorage.create(tmp_path, config.as_dict(), seed=99, name="prueba")


def test_create_saves_seed_and_settings(storage):
    assert storage.path.name.endswith("_prueba")
    assert storage.seed == 99
    assert storage.metadata["settings"]["GENOME_LENGTH"] == config.GENOME_LENGTH


def test_population_round_trip(storage, rng):
    population = [random_genome(rng) for _ in range(5)]
    storage.save_population(0, population)
    storage.save_population(3, population)
    loaded = storage.load_population(3)
    assert storage.last_generation() == 3
    np.testing.assert_array_equal(np.array(loaded), np.array(population))


def test_missing_population_raises_clear_error(storage):
    with pytest.raises(FileNotFoundError, match="generación 8"):
        storage.load_population(8)


def test_fitness_summary_and_discard(storage):
    storage.save_generation_fitness(0, [1.0, 2.0, 3.0])
    storage.save_generation_fitness(1, [2.0, 4.0, 6.0])
    summary = storage.read_summary()
    np.testing.assert_allclose(summary["best"], [3.0, 6.0])
    np.testing.assert_allclose(summary["mean"], [2.0, 4.0])
    np.testing.assert_allclose(summary["worst"], [1.0, 2.0])

    storage.discard_results_from(1)
    np.testing.assert_allclose(storage.read_summary()["generation"], [0])
    with (storage.path / "fitness.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 3


def test_best_round_trip(storage, rng):
    genome = random_genome(rng)
    weights = decode_genome(genome)
    storage.save_best(genome, weights, 2.5, generation=4, individual=7)
    best = storage.load_best()
    np.testing.assert_array_equal(best["genome"], genome)
    np.testing.assert_array_equal(best["weights"], weights)
    assert (best["fitness"], best["generation"], best["individual"]) == (2.5, 4, 7)


def test_latest_run_and_open_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        RunStorage.latest_run(tmp_path)
    with pytest.raises(FileNotFoundError):
        RunStorage.open(tmp_path / "no_existe")
    (tmp_path / "20240101-000000").mkdir()
    newer = RunStorage.create(tmp_path, {}, seed=1)
    assert RunStorage.latest_run(tmp_path) == newer.path


def test_check_compatible(storage):
    storage.check_compatible(config.as_dict())
    different = dict(config.as_dict(), BITS_PER_WEIGHT=4)
    with pytest.raises(ValueError, match="BITS_PER_WEIGHT"):
        storage.check_compatible(different)
