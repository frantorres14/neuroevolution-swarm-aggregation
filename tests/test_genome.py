"""Pruebas de creación y decodificación de genomas."""

import numpy as np
import pytest

from swarm import config
from swarm.genome import decode_genome, random_genome


def test_random_genome_is_binary_with_expected_length(rng):
    genome = random_genome(rng)
    assert genome.shape == (config.GENOME_LENGTH,)
    assert set(np.unique(genome)) <= {0, 1}


def test_all_zeros_and_all_ones_map_to_interval_ends():
    zeros = decode_genome(np.zeros(config.GENOME_LENGTH, dtype=np.int8))
    ones = decode_genome(np.ones(config.GENOME_LENGTH, dtype=np.int8))
    assert zeros.shape == (config.WEIGHT_COUNT,)
    np.testing.assert_allclose(zeros, config.WEIGHT_MIN)
    np.testing.assert_allclose(ones, config.WEIGHT_MAX)


def test_first_bit_is_most_significant():
    # 100000 = 32 → -3 + 6 * 32 / 63
    weights = decode_genome([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], bits_per_weight=6)
    np.testing.assert_allclose(weights, [-3 + 6 * 32 / 63, -3 + 6 / 63])


def test_values_are_inside_interval(rng):
    weights = decode_genome(random_genome(rng))
    assert weights.min() >= config.WEIGHT_MIN
    assert weights.max() <= config.WEIGHT_MAX


@pytest.mark.parametrize(
    "genome",
    [
        np.zeros(7, dtype=np.int8),  # no es múltiplo de 6
        np.full(12, 2),  # no binario
        np.zeros((2, 6)),  # no unidimensional
    ],
)
def test_invalid_genomes_raise(genome):
    with pytest.raises(ValueError):
        decode_genome(genome)
