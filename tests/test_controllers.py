"""Pruebas de los controladores con un módulo ``controller`` falso.

No sustituyen a correr la simulación en Webots: el supervisor falso responde con
velocidades fijas y los robots no se mueven. Sí verifican el protocolo de
mensajes, el filtrado por episodio, el guardado de resultados y los modos de
ejecución.
"""

import json

import numpy as np
import pytest

from swarm import config
from swarm.fitness import compute_fitness
from swarm.messages import decode_velocity, encode_weights
from swarm.neural_network import NeuralNetwork
from swarm.storage import RunStorage
from tests import fake_controller


# --- Robot ------------------------------------------------------------------


@pytest.fixture
def sbot(load_controller, monkeypatch):
    monkeypatch.setattr(fake_controller.Robot, "max_steps", 1)
    return load_controller("sbot_controller").SbotController()


def test_robot_stays_still_without_weights(sbot):
    sbot.run()
    assert sbot.left_motor.velocity == 0.0
    assert sbot.right_motor.velocity == 0.0
    assert sbot.emitter.sent == []


def test_robot_uses_received_weights_and_reports_speeds(sbot, rng):
    weights = rng.uniform(-3, 3, config.WEIGHT_COUNT)
    sbot.receiver.queue += ["mensaje inválido", encode_weights(7, weights)]
    sbot.run()

    inputs = np.full(config.INPUT_SIZE, fake_controller.Robot.sensor_value / 4095.0)
    expected = NeuralNetwork(weights).feedforward(inputs) * config.MAX_SPEED
    assert sbot.left_motor.velocity == pytest.approx(expected[0])
    assert sbot.right_motor.velocity == pytest.approx(expected[1])

    report = decode_velocity(sbot.emitter.sent[-1])
    assert (report.robot_name, report.episode) == ("e-puck(1)", 7)
    assert sbot.receiver.queue == []


def test_robot_inputs_are_normalized(sbot):
    inputs = sbot.read_sensors()
    assert inputs.shape == (config.INPUT_SIZE,)
    assert np.all((inputs >= 0) & (inputs <= 1))


# --- Supervisor -------------------------------------------------------------


@pytest.fixture
def supervisor_module(load_controller, short_run):
    return load_controller("supervisor_controller")


def test_episode_ignores_stale_reports_and_places_robots(supervisor_module, rng):
    swarm = supervisor_module.SwarmSupervisor()
    weights = np.zeros(config.WEIGHT_COUNT)
    fitness = swarm.run_episode(weights, rng)

    sent = json.loads(swarm.emitter.sent[-1])
    assert sent["episode"] == swarm.episode == 1

    starts = [tuple(node.getField("translation").value) for node in swarm.robot_nodes]
    assert len(set(starts)) == len(starts)
    assert set(starts) <= set(config.START_POSITIONS)
    assert all(node.reset_count == 1 for node in swarm.robot_nodes)

    # Los robots falsos no se mueven y reportan velocidades iguales en ambas ruedas,
    # así que S(t) = 1. Si se colaran los reportes viejos, el fitness sería menor.
    samples = config.EPISODE_DURATION_MS // config.SAMPLE_INTERVAL_MS
    positions = np.repeat(np.array(starts)[:, None, :], samples, axis=1)
    velocities = np.ones((len(starts), samples, 2))
    assert fitness == pytest.approx(compute_fitness(positions, velocities))


def test_evolution_creates_run_and_can_resume(supervisor_module, short_run, monkeypatch):
    supervisor_module.main()

    run_path = RunStorage.latest_run(short_run)
    storage = RunStorage.open(run_path)
    assert storage.seed == 7
    assert storage.last_generation() == config.GENERATIONS
    assert len(storage.read_summary()["generation"]) == config.GENERATIONS
    assert storage.load_best()["weights"].shape == (config.WEIGHT_COUNT,)

    monkeypatch.setattr(config, "RESUME_RUN", run_path.name)
    monkeypatch.setattr(config, "GENERATIONS", 3)
    supervisor_module.main()
    np.testing.assert_array_equal(storage.read_summary()["generation"], [0, 1, 2])
    assert storage.last_generation() == 3


def test_replay_runs_best_individual(supervisor_module, short_run, monkeypatch, capsys):
    supervisor_module.main()
    monkeypatch.setattr(config, "MODE", "replay")
    supervisor_module.main()
    output = capsys.readouterr().out
    assert "Reproduciendo el mejor individuo" in output
    assert output.count("Episodio") == config.REPLAY_EPISODES


def test_unknown_mode_raises(supervisor_module, monkeypatch):
    monkeypatch.setattr(config, "MODE", "otro")
    with pytest.raises(ValueError):
        supervisor_module.main()
