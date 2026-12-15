"""Pruebas del formato de mensajes."""

import json

import numpy as np
import pytest

from swarm import config
from swarm.messages import (
    MessageError,
    VelocityReport,
    decode_velocity,
    decode_weights,
    encode_velocity,
    encode_weights,
)


def test_weights_round_trip(rng):
    weights = rng.uniform(-3, 3, config.WEIGHT_COUNT)
    episode, decoded = decode_weights(encode_weights(12, weights))
    assert episode == 12
    np.testing.assert_array_equal(decoded, weights)


def test_messages_are_ascii(rng):
    message = encode_velocity("e-puck(1)", 1, 0.5, -0.5)
    message.encode("ascii")
    encode_weights(1, rng.uniform(-3, 3, config.WEIGHT_COUNT)).encode("ascii")


def test_velocity_round_trip():
    report = decode_velocity(encode_velocity("e-puck(3)", 4, 1.5, -2.0))
    assert report == VelocityReport("e-puck(3)", 4, 1.5, -2.0)


@pytest.mark.parametrize(
    "message",
    [
        "esto no es JSON",
        json.dumps({"type": "velocity", "episode": 1}),
        json.dumps({"type": "weights", "episode": 1, "weights": [0.0] * 3}),
        json.dumps({"type": "weights", "episode": "1", "weights": [0.0] * config.WEIGHT_COUNT}),
        json.dumps({"type": "weights", "episode": 1, "weights": ["a"] * config.WEIGHT_COUNT}),
        '{"type": "weights", "episode": 1, "weights": [NaN' + ", 0" * (config.WEIGHT_COUNT - 1) + "]}",
    ],
)
def test_invalid_weights_messages_raise(message):
    with pytest.raises(MessageError):
        decode_weights(message)


@pytest.mark.parametrize(
    "message",
    [
        json.dumps({"type": "weights", "episode": 1}),
        json.dumps({"type": "velocity", "robot": "a", "episode": 1, "left": 1.0}),
        json.dumps({"type": "velocity", "robot": "a", "episode": True, "left": 1.0, "right": 1.0}),
    ],
)
def test_invalid_velocity_messages_raise(message):
    with pytest.raises(MessageError):
        decode_velocity(message)
