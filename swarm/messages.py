"""Formato de los mensajes entre el supervisor y los robots.

La comunicación usa los dispositivos Emitter y Receiver de Webots, que funcionan
como radios: un Emitter envía paquetes por un canal y todos los Receiver del mismo
canal los reciben en el siguiente paso de simulación.

* Canal ``WEIGHTS_CHANNEL``: el supervisor envía a todos los robots los pesos de la
  red que deben usar en el episodio actual.
* Canal ``VELOCITY_CHANNEL``: cada robot reporta al supervisor, en cada paso, las
  velocidades que aplicó a sus ruedas.

Los mensajes son texto JSON (solo ASCII). Cada mensaje lleva el número de episodio;
así el supervisor descarta los reportes que los robots envían con pesos viejos,
antes de recibir los nuevos.
"""

import json
import math
from dataclasses import dataclass

import numpy as np

from swarm import config

WEIGHTS_TYPE = "weights"
VELOCITY_TYPE = "velocity"


class MessageError(ValueError):
    """El mensaje recibido no tiene el formato esperado."""


@dataclass(frozen=True)
class VelocityReport:
    """Reporte de velocidades de un robot.

    Attributes:
        robot_name (str): Valor del campo ``name`` del robot en el mundo.
        episode (int): Episodio al que corresponden las velocidades.
        left (float): Velocidad de la rueda izquierda (rad/s).
        right (float): Velocidad de la rueda derecha (rad/s).
    """

    robot_name: str
    episode: int
    left: float
    right: float


def encode_weights(episode, weights):
    """Crea el mensaje con los pesos de un episodio.

    Args:
        episode (int): Número de episodio.
        weights (array_like): Pesos de la red.

    Returns:
        str: Mensaje JSON.
    """
    return json.dumps({
        "type": WEIGHTS_TYPE,
        "episode": int(episode),
        "weights": [float(value) for value in np.asarray(weights).ravel()],
    })


def decode_weights(message, expected_count=config.WEIGHT_COUNT):
    """Lee un mensaje de pesos y valida su contenido.

    Args:
        message (str): Mensaje recibido.
        expected_count (int): Número de pesos que espera la red del robot.

    Returns:
        tuple[int, numpy.ndarray]: Número de episodio y pesos.

    Raises:
        MessageError: Si el mensaje no es JSON válido, no es de tipo ``"weights"``,
            no tiene ``expected_count`` pesos o algún peso no es un número finito.
    """
    data = _load(message, WEIGHTS_TYPE)
    episode = _get_int(data, "episode")
    weights = data.get("weights")
    if not isinstance(weights, list) or len(weights) != expected_count:
        count = len(weights) if isinstance(weights, list) else "ningún"
        raise MessageError(f"Se esperaban {expected_count} pesos; el mensaje trae {count}.")
    if not all(_is_finite_number(value) for value in weights):
        raise MessageError("Todos los pesos deben ser números finitos.")
    return episode, np.array(weights, dtype=float)


def encode_velocity(robot_name, episode, left, right):
    """Crea el mensaje con las velocidades de un robot.

    Args:
        robot_name (str): Nombre del robot.
        episode (int): Episodio al que corresponden las velocidades.
        left (float): Velocidad de la rueda izquierda.
        right (float): Velocidad de la rueda derecha.

    Returns:
        str: Mensaje JSON.
    """
    return json.dumps({
        "type": VELOCITY_TYPE,
        "robot": str(robot_name),
        "episode": int(episode),
        "left": float(left),
        "right": float(right),
    })


def decode_velocity(message):
    """Lee un mensaje de velocidades.

    Args:
        message (str): Mensaje recibido.

    Returns:
        VelocityReport: Contenido del mensaje.

    Raises:
        MessageError: Si el mensaje no es JSON válido, no es de tipo ``"velocity"``
            o le falta algún campo.
    """
    data = _load(message, VELOCITY_TYPE)
    robot_name = data.get("robot")
    if not isinstance(robot_name, str):
        raise MessageError("Falta el nombre del robot.")
    speeds = []
    for key in ("left", "right"):
        value = data.get(key)
        if not _is_finite_number(value):
            raise MessageError(f"La velocidad {key!r} debe ser un número finito.")
        speeds.append(float(value))
    return VelocityReport(robot_name, _get_int(data, "episode"), *speeds)


def _load(message, expected_type):
    """Decodifica el JSON y verifica el tipo de mensaje."""
    try:
        data = json.loads(message)
    except (TypeError, json.JSONDecodeError) as error:
        raise MessageError(f"El mensaje no es JSON válido: {error}") from error
    if not isinstance(data, dict) or data.get("type") != expected_type:
        raise MessageError(f"Se esperaba un mensaje de tipo {expected_type!r}.")
    return data


def _get_int(data, key):
    """Lee un campo entero (no booleano) del mensaje."""
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise MessageError(f"El campo {key!r} debe ser un entero.")
    return value


def _is_finite_number(value):
    """Indica si ``value`` es un int o float finito (no booleano)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
