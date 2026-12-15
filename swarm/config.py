"""Parámetros del proyecto.

Este archivo es la única fuente de los parámetros que usan el supervisor, el
controlador de los robots, los scripts y las pruebas. Para cambiar una corrida
solo hay que editar este archivo.

Los valores derivados (por ejemplo ``GENOME_LENGTH``) se calculan a partir de los
demás; no se editan a mano.

Los canales de comunicación (``WEIGHTS_CHANNEL`` y ``VELOCITY_CHANNEL``) también
están escritos en los nodos Emitter/Receiver de ``worlds/Aggregation.wbt``. Si se
cambian aquí, hay que cambiarlos también en el mundo.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
"""Path: Carpeta raíz del proyecto."""

# ---------------------------------------------------------------------------
# Modo de ejecución
# ---------------------------------------------------------------------------

MODE = "evolve"
"""str: ``"evolve"`` evoluciona una población; ``"replay"`` reproduce el mejor
genoma guardado de una corrida sin evolucionar."""

RESULTS_DIR = PROJECT_ROOT / "results"
"""Path: Carpeta donde se crea una subcarpeta por corrida."""

RUN_NAME = None
"""str | None: Sufijo opcional para el nombre de la carpeta de una corrida nueva
(por ejemplo ``"prueba_mutacion"``)."""

RESUME_RUN = None
"""str | None: Nombre de una carpeta dentro de ``RESULTS_DIR`` para continuar esa
corrida desde la última generación guardada. ``None`` crea una corrida nueva."""

SEED = None
"""int | None: Semilla aleatoria de una corrida nueva. ``None`` elige una al azar.
La semilla usada siempre se guarda en el ``config.json`` de la corrida."""

REPLAY_RUN = None
"""str | None: Carpeta (dentro de ``RESULTS_DIR``) cuyo mejor genoma se reproduce
en modo ``"replay"``. ``None`` usa la corrida más reciente."""

REPLAY_EPISODES = None
"""int | None: Número de episodios a reproducir. ``None`` reproduce sin fin."""

# ---------------------------------------------------------------------------
# Algoritmo genético
# ---------------------------------------------------------------------------

POPULATION_SIZE = 20
"""int: Individuos por generación."""

GENERATIONS = 50
"""int: Generaciones que se evalúan en una corrida."""

SELECTION_METHOD = "tournament"
"""str: ``"tournament"`` (torneo) o ``"roulette"`` (ruleta)."""

TOURNAMENT_SIZE = 5
"""int: Individuos que compiten en cada torneo."""

CROSSOVER_METHOD = "two_point"
"""str: ``"one_point"`` o ``"two_point"``."""

TRIALS_PER_INDIVIDUAL = 1
"""int: Episodios con posiciones iniciales distintas que se promedian para obtener
el fitness de un individuo. Más episodios dan un fitness menos ruidoso, a cambio
de más tiempo de simulación."""

# ---------------------------------------------------------------------------
# Robots y sensores
# ---------------------------------------------------------------------------

ROBOT_DEFS = ("SBOT1", "SBOT2", "SBOT3", "SBOT4", "SBOT5", "SBOT6")
"""tuple[str, ...]: Nombres DEF de los robots en el mundo."""

MAX_SPEED = 6.28
"""float: Velocidad angular máxima de las ruedas del e-puck (rad/s)."""

LEFT_MOTOR_NAME = "left wheel motor"
RIGHT_MOTOR_NAME = "right wheel motor"

DISTANCE_SENSOR_NAMES = tuple(f"ps{i}" for i in range(8))
"""tuple[str, ...]: Sensores de proximidad infrarrojos."""

LIGHT_SENSOR_NAMES = tuple(f"ls{i}" for i in range(8))
"""tuple[str, ...]: Sensores de luz."""

DISTANCE_SENSOR_MAX = 4095.0
"""float: Valor máximo de los sensores de proximidad (tabla de búsqueda del mundo)."""

LIGHT_SENSOR_MAX = 4095.0
"""float: Valor máximo de los sensores de luz (tabla de búsqueda del mundo)."""

LED_NAME = "led8"
"""str: LED que cada robot enciende para que los demás lo detecten."""

ROBOT_RADIUS = 0.08
"""float: Radio (m) que usa la función de fitness para definir la distancia de
agregación."""

# ---------------------------------------------------------------------------
# Comunicación (debe coincidir con worlds/Aggregation.wbt)
# ---------------------------------------------------------------------------

EMITTER_NAME = "emitter"
RECEIVER_NAME = "receiver"

WEIGHTS_CHANNEL = 1
"""int: Canal por el que el supervisor envía los pesos a los robots."""

VELOCITY_CHANNEL = 2
"""int: Canal por el que los robots reportan sus velocidades al supervisor."""

# ---------------------------------------------------------------------------
# Red neuronal
# ---------------------------------------------------------------------------

INPUT_SIZE = len(DISTANCE_SENSOR_NAMES) + len(LIGHT_SENSOR_NAMES)
HIDDEN_SIZE = 4
OUTPUT_SIZE = 2

WEIGHT_COUNT = INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * OUTPUT_SIZE + OUTPUT_SIZE
"""int: Pesos y sesgos de la red (derivado)."""

# ---------------------------------------------------------------------------
# Genoma
# ---------------------------------------------------------------------------

BITS_PER_WEIGHT = 6
"""int: Bits que codifican cada peso (2**6 = 64 valores posibles)."""

WEIGHT_MIN = -3.0
WEIGHT_MAX = 3.0

GENOME_LENGTH = WEIGHT_COUNT * BITS_PER_WEIGHT
"""int: Bits del genoma (derivado)."""

MUTATION_RATE = 1 / GENOME_LENGTH
"""float: Probabilidad de invertir cada bit; en promedio, un bit por hijo."""

# ---------------------------------------------------------------------------
# Episodios
# ---------------------------------------------------------------------------

EPISODE_DURATION_MS = 90_000
"""int: Duración de un episodio en tiempo simulado (ms)."""

SAMPLE_INTERVAL_MS = 5_000
"""int: Cada cuánto se registran posiciones y velocidades (ms)."""

START_POSITIONS = tuple(
    (x, y, 0.0)
    for y in (0.60, 0.20, -0.20, -0.60)
    for x in (-0.60, -0.20, 0.20, 0.60)
)
"""tuple[tuple[float, float, float], ...]: Cuadrícula 4×4 de posiciones iniciales;
cada robot recibe una celda distinta al azar."""


def as_dict():
    """Devuelve los parámetros en mayúsculas como un diccionario serializable a JSON.

    Se guarda en el ``config.json`` de cada corrida para saber con qué parámetros
    se obtuvo.

    Returns:
        dict: Nombre del parámetro → valor. Las tuplas se convierten a listas. Las
        rutas (``PROJECT_ROOT``, ``RESULTS_DIR``) se omiten porque dependen de la
        computadora y revelarían rutas locales si se publican los resultados.
    """

    def to_json(value):
        if isinstance(value, tuple):
            return [to_json(item) for item in value]
        return value

    return {
        name: to_json(value)
        for name, value in globals().items()
        if name.isupper() and not isinstance(value, Path)
    }
