"""Función de fitness de la tarea de agregación.

El fitness de un episodio es el promedio, sobre los instantes muestreados, de
``A(t) · S(t)``:

* ``A(t)`` (agregación) suma, para cada robot, qué tan cerca está del centroide
  del grupo: 1 si está a menos de ``r = radio / sin(π / n)``, 0 si está a más de
  ``2r`` y una interpolación lineal entre ambos. Va de 0 a ``n``.
* ``S(t)`` (rectitud) promedia ``1 - |izq - der| / (2 · velocidad máxima)``: vale 1
  si las dos ruedas giran igual (avanzar recto o estar quieto) y 0 si giran en
  sentidos opuestos a velocidad máxima.

El promedio se divide entre ``n`` (el número de robots), así que el fitness va
de 0 a 1 sin importar cuántos robots haya.
"""

import numpy as np

from swarm import config


def aggregation_scores(positions, robot_radius=config.ROBOT_RADIUS):
    """Calcula A(t) para cada instante.

    Args:
        positions (array_like): Posiciones con forma ``(robots, instantes, k)``,
            ``k >= 2``. Solo se usan las coordenadas x e y.
        robot_radius (float): Radio de un robot (m).

    Returns:
        numpy.ndarray: Vector ``(instantes,)`` con valores entre 0 y el número de robots.
    """
    xy = np.asarray(positions, dtype=float)[..., :2]
    robot_count = xy.shape[0]
    inner_radius = robot_radius / np.sin(np.pi / robot_count)
    outer_radius = 2 * inner_radius

    centroids = xy.mean(axis=0)
    distances = np.linalg.norm(xy - centroids, axis=-1)
    closeness = np.clip((outer_radius - distances) / (outer_radius - inner_radius), 0.0, 1.0)
    return closeness.sum(axis=0)


def straightness_scores(velocities, max_speed=config.MAX_SPEED):
    """Calcula S(t) para cada instante.

    Args:
        velocities (array_like): Velocidades de las ruedas con forma
            ``(robots, instantes, 2)``: ``[..., 0]`` izquierda y ``[..., 1]`` derecha.
        max_speed (float): Velocidad máxima de una rueda.

    Returns:
        numpy.ndarray: Vector ``(instantes,)`` con valores entre 0 y 1.
    """
    velocities = np.asarray(velocities, dtype=float)
    differences = np.abs(velocities[..., 0] - velocities[..., 1])
    return (1 - differences / (2 * max_speed)).mean(axis=0)


def compute_fitness(
    positions,
    velocities,
    robot_radius=config.ROBOT_RADIUS,
    max_speed=config.MAX_SPEED,
):
    """Calcula el fitness de un episodio.

    Args:
        positions (array_like): Posiciones con forma ``(robots, instantes, k)``, ``k >= 2``.
        velocities (array_like): Velocidades con forma ``(robots, instantes, 2)``.
        robot_radius (float): Radio de un robot (m).
        max_speed (float): Velocidad máxima de una rueda.

    Returns:
        float: Fitness entre 0 y 1 (normalizado entre el número de robots).

    Raises:
        ValueError: Si las formas no coinciden, hay menos de 2 robots o no hay instantes.
    """
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    if positions.ndim != 3 or positions.shape[2] < 2:
        raise ValueError(f"positions debe tener forma (robots, instantes, k>=2); tiene {positions.shape}.")
    if velocities.ndim != 3 or velocities.shape[2] != 2:
        raise ValueError(f"velocities debe tener forma (robots, instantes, 2); tiene {velocities.shape}.")
    if positions.shape[:2] != velocities.shape[:2]:
        raise ValueError(
            f"positions {positions.shape[:2]} y velocities {velocities.shape[:2]} no coinciden en "
            "robots e instantes."
        )
    if positions.shape[0] < 2:
        raise ValueError("Se necesitan al menos 2 robots.")
    if positions.shape[1] == 0:
        raise ValueError("No hay instantes muestreados.")

    scores = aggregation_scores(positions, robot_radius) * straightness_scores(velocities, max_speed)
    robot_count = positions.shape[0]
    return float(scores.mean() / robot_count)
