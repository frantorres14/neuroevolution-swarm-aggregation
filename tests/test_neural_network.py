"""Pruebas de la red neuronal."""

import numpy as np
import pytest

from swarm import config
from swarm.neural_network import NeuralNetwork, parameter_count


def test_wrong_number_of_weights_raises():
    with pytest.raises(ValueError):
        NeuralNetwork(np.zeros(config.WEIGHT_COUNT - 1))


def test_wrong_number_of_inputs_raises():
    network = NeuralNetwork(np.zeros(config.WEIGHT_COUNT))
    with pytest.raises(ValueError):
        network.feedforward(np.zeros(config.INPUT_SIZE + 1))


def test_zero_weights_give_zero_output():
    network = NeuralNetwork(np.zeros(config.WEIGHT_COUNT))
    np.testing.assert_allclose(network.feedforward(np.ones(config.INPUT_SIZE)), 0.0)


def test_outputs_are_bounded(rng):
    network = NeuralNetwork(rng.uniform(-3, 3, config.WEIGHT_COUNT))
    outputs = network.feedforward(rng.random(config.INPUT_SIZE))
    assert outputs.shape == (config.OUTPUT_SIZE,)
    assert np.all(np.abs(outputs) < 1)


def test_weights_are_read_in_documented_order():
    # Red 1-1-1: [peso entrada→oculta, sesgo oculto, peso oculta→salida, sesgo salida]
    assert parameter_count(1, 1, 1) == 4
    network = NeuralNetwork([0.5, 0.1, 2.0, -0.3], input_size=1, hidden_size=1, output_size=1)
    expected = np.tanh(2.0 * np.tanh(0.5 * 0.8 + 0.1) - 0.3)
    np.testing.assert_allclose(network.feedforward([0.8]), [expected])
