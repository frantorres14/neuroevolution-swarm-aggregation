"""Controlador del supervisor: evoluciona o reproduce el comportamiento de agregación.

El modo se elige con ``MODE`` en ``swarm/config.py``:

* ``"evolve"``: crea una corrida nueva (o continúa ``RESUME_RUN``), evalúa cada
  individuo en la simulación y guarda los resultados en ``results/<corrida>/``.
* ``"replay"``: carga el mejor individuo de una corrida y lo simula episodio tras
  episodio, mostrando su fitness, sin evolucionar.

Al terminar, la simulación queda en pausa.
"""

import sys
from pathlib import Path

# Permite importar el paquete compartido ``swarm`` desde la raíz del proyecto.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from controller import Supervisor  # noqa: E402

from swarm import config  # noqa: E402
from swarm.fitness import compute_fitness  # noqa: E402
from swarm.genetic_algorithm import GeneticAlgorithm  # noqa: E402
from swarm.genome import decode_genome, random_genome  # noqa: E402
from swarm.messages import MessageError, decode_velocity, encode_weights  # noqa: E402
from swarm.storage import RunStorage  # noqa: E402


class SimulationStopped(Exception):
    """Webots detuvo la simulación (por ejemplo, al cerrar o recargar el mundo)."""


class SwarmSupervisor:
    """Ejecuta episodios: coloca los robots, les envía pesos y mide el fitness.

    Attributes:
        supervisor (controller.Supervisor): Interfaz de supervisor de Webots.
        timestep (int): Paso de simulación (ms).
        robot_nodes (list[controller.Node]): Nodos de los robots, en el orden de
            ``config.ROBOT_DEFS``.
        episode (int): Número del último episodio iniciado.
    """

    def __init__(self):
        """Obtiene los nodos de los robots y habilita la radio del supervisor.

        Raises:
            RuntimeError: Si algún ``DEF`` de ``config.ROBOT_DEFS`` no existe en el mundo.
        """
        self.supervisor = Supervisor()
        self.timestep = int(self.supervisor.getBasicTimeStep())

        self.robot_nodes = [self._get_robot_node(def_name) for def_name in config.ROBOT_DEFS]
        self._translation_fields = [node.getField("translation") for node in self.robot_nodes]
        self._rotation_fields = [node.getField("rotation") for node in self.robot_nodes]
        self._index_by_name = {
            node.getField("name").getSFString(): index
            for index, node in enumerate(self.robot_nodes)
        }

        self.emitter = self.supervisor.getDevice(config.EMITTER_NAME)
        self.receiver = self.supervisor.getDevice(config.RECEIVER_NAME)
        self.receiver.enable(self.timestep)

        self.episode = 0

    def _get_robot_node(self, def_name):
        """Busca un robot por su nombre DEF.

        Args:
            def_name (str): Nombre DEF del robot.

        Returns:
            controller.Node: Nodo del robot.

        Raises:
            RuntimeError: Si no existe.
        """
        node = self.supervisor.getFromDef(def_name)
        if node is None:
            raise RuntimeError(f"No existe un robot con DEF {def_name} en el mundo.")
        return node

    def step(self):
        """Avanza un paso de simulación.

        Raises:
            SimulationStopped: Si Webots terminó la simulación.
        """
        if self.supervisor.step(self.timestep) == -1:
            raise SimulationStopped

    def pause(self):
        """Pone la simulación en pausa."""
        self.supervisor.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)

    def evaluate(self, weights, rng):
        """Calcula el fitness de unos pesos promediando varios episodios.

        Args:
            weights (numpy.ndarray): Pesos de la red que usarán todos los robots.
            rng (numpy.random.Generator): Generador para las posiciones iniciales.

        Returns:
            float: Fitness promedio de ``config.TRIALS_PER_INDIVIDUAL`` episodios.
        """
        return float(np.mean([
            self.run_episode(weights, rng) for _ in range(config.TRIALS_PER_INDIVIDUAL)
        ]))

    def run_episode(self, weights, rng):
        """Simula un episodio completo y devuelve su fitness.

        Args:
            weights (numpy.ndarray): Pesos de la red que usarán todos los robots.
            rng (numpy.random.Generator): Generador para las posiciones iniciales.

        Returns:
            float: Fitness del episodio.

        Raises:
            SimulationStopped: Si Webots terminó la simulación.
        """
        self.episode += 1
        self._place_robots(rng)
        self.emitter.send(encode_weights(self.episode, weights))

        robot_count = len(self.robot_nodes)
        latest_velocities = np.zeros((robot_count, 2))
        position_samples = []
        velocity_samples = []

        elapsed = 0
        next_sample = config.SAMPLE_INTERVAL_MS
        while elapsed < config.EPISODE_DURATION_MS:
            self.step()
            elapsed += self.timestep
            self._update_velocities(latest_velocities)
            if elapsed >= next_sample:
                next_sample += config.SAMPLE_INTERVAL_MS
                position_samples.append([field.getSFVec3f() for field in self._translation_fields])
                velocity_samples.append(latest_velocities.copy())

        # Las muestras se guardan como (instantes, robots, ...); fitness espera (robots, instantes, ...).
        positions = np.transpose(np.array(position_samples), (1, 0, 2))
        velocities = np.transpose(np.array(velocity_samples), (1, 0, 2))
        return compute_fitness(positions, velocities)

    def _place_robots(self, rng):
        """Coloca cada robot en una celda distinta de la cuadrícula con orientación aleatoria.

        Args:
            rng (numpy.random.Generator): Generador de números aleatorios.
        """
        self.supervisor.simulationResetPhysics()
        cells = rng.choice(len(config.START_POSITIONS), size=len(self.robot_nodes), replace=False)
        for node, translation, rotation, cell in zip(
            self.robot_nodes, self._translation_fields, self._rotation_fields, cells
        ):
            translation.setSFVec3f(list(config.START_POSITIONS[cell]))
            rotation.setSFRotation([0.0, 0.0, 1.0, float(rng.uniform(0.0, 2 * np.pi))])
            node.resetPhysics()

    def _update_velocities(self, latest_velocities):
        """Lee los reportes de los robots y actualiza la última velocidad de cada uno.

        Se ignoran los reportes de episodios anteriores (enviados antes de que el
        robot recibiera los pesos nuevos) y los mensajes mal formados.

        Args:
            latest_velocities (numpy.ndarray): Matriz ``(robots, 2)`` que se actualiza.
        """
        while self.receiver.getQueueLength() > 0:
            message = self.receiver.getString()
            self.receiver.nextPacket()
            try:
                report = decode_velocity(message)
            except MessageError as error:
                print(f"Mensaje de velocidad ignorado: {error}", file=sys.stderr)
                continue
            index = self._index_by_name.get(report.robot_name)
            if report.episode == self.episode and index is not None:
                latest_velocities[index] = (report.left, report.right)


def start_or_resume_run():
    """Prepara la corrida de evolución.

    Si ``config.RESUME_RUN`` tiene un nombre, continúa esa corrida desde la última
    población guardada; si no, crea una corrida nueva con una población aleatoria.

    Returns:
        tuple[RunStorage, int, list[numpy.ndarray]]: La corrida, la generación con
        la que se empieza y su población.

    Raises:
        FileNotFoundError: Si la corrida a continuar no existe o no tiene poblaciones.
        ValueError: Si los parámetros actuales no son compatibles con esa corrida.
    """
    settings = config.as_dict()

    if config.RESUME_RUN:
        storage = RunStorage.open(config.RESULTS_DIR / config.RESUME_RUN)
        storage.check_compatible(settings)
        generation = storage.last_generation()
        if generation is None:
            raise FileNotFoundError(f"La corrida {config.RESUME_RUN} no tiene poblaciones guardadas.")
        storage.discard_results_from(generation)
        print(f"Continuando la corrida {storage.path.name} desde la generación {generation}.")
        return storage, generation, storage.load_population(generation)

    seed = config.SEED if config.SEED is not None else int(np.random.default_rng().integers(2**32))
    storage = RunStorage.create(config.RESULTS_DIR, settings, seed, config.RUN_NAME)
    rng = np.random.default_rng(seed)
    population = [random_genome(rng) for _ in range(config.POPULATION_SIZE)]
    storage.save_population(0, population)
    print(f"Corrida nueva {storage.path.name} (semilla {seed}).")
    return storage, 0, population


def run_evolution(swarm):
    """Evoluciona la población hasta ``config.GENERATIONS`` generaciones.

    Cada generación usa su propio generador aleatorio, derivado de la semilla de
    la corrida y del número de generación, así que continuar una corrida produce
    la misma secuencia aleatoria que si no se hubiera interrumpido.

    Args:
        swarm (SwarmSupervisor): Supervisor que ejecuta los episodios.
    """
    storage, start_generation, population = start_or_resume_run()
    try:
        best_fitness = storage.load_best()["fitness"]
    except FileNotFoundError:
        best_fitness = -np.inf

    for generation in range(start_generation, config.GENERATIONS):
        rng = np.random.default_rng([storage.seed, generation + 1])
        print(f"Generación {generation + 1}/{config.GENERATIONS}")

        fitnesses = []
        for index, genome in enumerate(population):
            weights = decode_genome(genome)
            fitness = swarm.evaluate(weights, rng)
            fitnesses.append(fitness)
            print(f"    Individuo {index + 1}/{len(population)}: fitness {fitness:.4f}")

            if fitness > best_fitness:
                best_fitness = fitness
                storage.save_best(genome, weights, fitness, generation, index)

        storage.save_generation_fitness(generation, fitnesses)
        print(f"    Mejor {max(fitnesses):.4f} · promedio {np.mean(fitnesses):.4f}")

        algorithm = GeneticAlgorithm(rng)
        population = algorithm.next_generation(population, fitnesses)
        storage.save_population(generation + 1, population)

    print(f"Evolución terminada. Resultados en {storage.path}")


def run_replay(swarm):
    """Simula el mejor individuo de una corrida sin evolucionar.

    Args:
        swarm (SwarmSupervisor): Supervisor que ejecuta los episodios.

    Raises:
        FileNotFoundError: Si no hay corrida o no tiene ``best.json``.
        ValueError: Si los pesos guardados no corresponden a la red actual.
    """
    if config.REPLAY_RUN:
        path = config.RESULTS_DIR / config.REPLAY_RUN
    else:
        path = RunStorage.latest_run(config.RESULTS_DIR)
    best = RunStorage.open(path).load_best()

    weights = best["weights"]
    if weights.size != config.WEIGHT_COUNT:
        raise ValueError(
            f"El mejor individuo de {path.name} tiene {weights.size} pesos y la red actual "
            f"espera {config.WEIGHT_COUNT}."
        )

    print(
        f"Reproduciendo el mejor individuo de {path.name}: generación {best['generation']}, "
        f"individuo {best['individual']}, fitness {best['fitness']:.4f}."
    )
    rng = np.random.default_rng()
    episode = 0
    while config.REPLAY_EPISODES is None or episode < config.REPLAY_EPISODES:
        episode += 1
        print(f"    Episodio {episode}: fitness {swarm.run_episode(weights, rng):.4f}")


def main():
    """Punto de entrada del controlador.

    Raises:
        ValueError: Si ``config.MODE`` no es ``"evolve"`` ni ``"replay"``.
    """
    modes = {"evolve": run_evolution, "replay": run_replay}
    if config.MODE not in modes:
        raise ValueError(f"MODE desconocido: {config.MODE!r}. Opciones: {tuple(modes)}.")

    swarm = SwarmSupervisor()
    try:
        modes[config.MODE](swarm)
    except SimulationStopped:
        return
    swarm.pause()


if __name__ == "__main__":
    main()
