"""Pruebas del algoritmo genético."""

import numpy as np
import pytest

from swarm import config
from swarm.genetic_algorithm import CROSSOVER_METHODS, SELECTION_METHODS, GeneticAlgorithm
from swarm.genome import random_genome

FITNESS_CASES = {
    "todos_cero": [0.0] * 20,
    "uno_distinto": [0.0] * 19 + [0.4],
    "todos_iguales": [0.5] * 20,
    "variados": list(np.linspace(0.5, 0.6, 20)),
}


@pytest.mark.parametrize("selection", SELECTION_METHODS)
@pytest.mark.parametrize("crossover", CROSSOVER_METHODS)
@pytest.mark.parametrize("fitnesses", FITNESS_CASES.values(), ids=FITNESS_CASES.keys())
def test_next_generation_is_valid(rng, selection, crossover, fitnesses):
    population = [random_genome(rng) for _ in fitnesses]
    algorithm = GeneticAlgorithm(rng, selection, crossover)
    offspring = algorithm.next_generation(population, fitnesses)
    assert len(offspring) == len(population)
    for child in offspring:
        assert child.shape == (config.GENOME_LENGTH,)
        assert set(np.unique(child)) <= {0, 1}


@pytest.mark.parametrize("method", ["roulette_selection", "tournament_selection"])
def test_selection_returns_two_distinct_parents(rng, method):
    algorithm = GeneticAlgorithm(rng)
    fitnesses = np.linspace(0, 1, 10)
    for _ in range(200):
        first, second = getattr(algorithm, method)(fitnesses)
        assert first != second


def test_roulette_never_selects_worst_and_favors_best(rng):
    algorithm = GeneticAlgorithm(rng)
    fitnesses = np.linspace(0.5, 0.6, 20)
    counts = np.zeros(20)
    for _ in range(5000):
        for index in algorithm.roulette_selection(fitnesses):
            counts[index] += 1
    assert counts[0] == 0
    assert counts[-1] > counts[1]


def test_tournament_returns_two_best_when_everyone_competes(rng):
    algorithm = GeneticAlgorithm(rng, tournament_size=5)
    assert algorithm.tournament_selection(np.array([0.1, 0.9, 0.3, 0.8, 0.2])) == (1, 3)


@pytest.mark.parametrize("method", ["one_point_crossover", "two_point_crossover"])
def test_crossover_combines_both_parents(rng, method):
    algorithm = GeneticAlgorithm(rng)
    zeros = np.zeros(config.GENOME_LENGTH, dtype=np.int8)
    ones = np.ones(config.GENOME_LENGTH, dtype=np.int8)
    child = getattr(algorithm, method)(zeros, ones)
    assert child.shape == zeros.shape
    assert 0 < child.sum() < config.GENOME_LENGTH


def test_mutation_extremes_and_does_not_modify_input(rng):
    genome = np.zeros(config.GENOME_LENGTH, dtype=np.int8)
    np.testing.assert_array_equal(GeneticAlgorithm(rng, mutation_rate=0.0).mutate(genome), genome)
    mutated = GeneticAlgorithm(rng, mutation_rate=1.0).mutate(genome)
    np.testing.assert_array_equal(mutated, 1)
    assert mutated.dtype == genome.dtype
    assert genome.sum() == 0


def test_default_mutation_flips_about_one_bit_per_child(rng):
    algorithm = GeneticAlgorithm(rng)
    genome = np.zeros(config.GENOME_LENGTH, dtype=np.int8)
    flips = [algorithm.mutate(genome).sum() for _ in range(5000)]
    assert np.mean(flips) == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"selection_method": "otro"},
        {"crossover_method": "otro"},
        {"mutation_rate": 1.5},
        {"tournament_size": 1},
    ],
)
def test_invalid_settings_raise(rng, kwargs):
    with pytest.raises(ValueError):
        GeneticAlgorithm(rng, **kwargs)
