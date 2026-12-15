"""Pruebas de consistencia de los parámetros."""

import json

from swarm import config
from swarm.neural_network import parameter_count


def test_weight_count_matches_network():
    assert config.WEIGHT_COUNT == parameter_count(
        config.INPUT_SIZE, config.HIDDEN_SIZE, config.OUTPUT_SIZE
    )


def test_genome_length():
    assert config.WEIGHT_COUNT == 78
    assert config.GENOME_LENGTH == 78 * 6


def test_enough_start_positions_for_all_robots():
    assert len(set(config.START_POSITIONS)) >= len(config.ROBOT_DEFS)


def test_as_dict_is_json_serializable_and_has_no_paths():
    settings = config.as_dict()
    json.dumps(settings)
    assert "RESULTS_DIR" not in settings
    assert settings["GENOME_LENGTH"] == config.GENOME_LENGTH
