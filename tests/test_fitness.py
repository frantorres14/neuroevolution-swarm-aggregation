"""Pruebas de la función de fitness."""

import numpy as np
import pytest

from swarm import config
from swarm.fitness import aggregation_scores, compute_fitness, straightness_scores

ROBOTS = 6
SAMPLES = 3


def still(velocity=(0.0, 0.0)):
    return np.tile(velocity, (ROBOTS, SAMPLES, 1))


def test_robots_together_and_still_get_maximum_fitness():
    positions = np.zeros((ROBOTS, SAMPLES, 3))
    assert compute_fitness(positions, still()) == pytest.approx(1.0)


def test_fitness_is_normalized_by_robot_count():
    # Con 3 robots juntos y quietos el fitness también vale 1.
    positions = np.zeros((3, SAMPLES, 3))
    velocities = np.zeros((3, SAMPLES, 2))
    assert compute_fitness(positions, velocities) == pytest.approx(1.0)


def test_robots_far_apart_get_zero():
    angles = np.linspace(0, 2 * np.pi, ROBOTS, endpoint=False)
    ring = np.stack([10 * np.cos(angles), 10 * np.sin(angles)], axis=-1)
    positions = np.repeat(ring[:, None, :], SAMPLES, axis=1)
    assert compute_fitness(positions, still()) == pytest.approx(0.0)


def test_spinning_in_place_gets_zero():
    positions = np.zeros((ROBOTS, SAMPLES, 3))
    spinning = still((config.MAX_SPEED, -config.MAX_SPEED))
    assert compute_fitness(positions, spinning) == pytest.approx(0.0)


def test_straightness_uses_velocities_not_positions():
    # Regresión: S(t) usaba las posiciones en lugar de las velocidades.
    velocities = still((1.0, 1.0 + config.MAX_SPEED))
    np.testing.assert_allclose(straightness_scores(velocities), 0.5)


def test_aggregation_interpolates_linearly():
    inner = config.ROBOT_RADIUS / np.sin(np.pi / 2)
    # Dos robots a distancia 1.5·inner del centroide: a medio camino entre r y 2r.
    positions = np.array([[[1.5 * inner, 0.0]], [[-1.5 * inner, 0.0]]])
    np.testing.assert_allclose(aggregation_scores(positions), [1.0])


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError):
        compute_fitness(np.zeros((ROBOTS, SAMPLES, 3)), np.zeros((ROBOTS, SAMPLES + 1, 2)))
