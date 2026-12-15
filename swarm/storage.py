"""Carpetas de resultados por corrida.

Cada corrida se guarda en ``results/<AAAAMMDD-HHMMSS>[_<nombre>]/`` con:

* ``config.json``: semilla, fecha y todos los parámetros de ``swarm.config``.
* ``populations/generation_<NNN>.csv``: genomas de cada generación, uno por fila.
  La generación 0 es la población aleatoria inicial.
* ``fitness.csv``: fitness de cada individuo de cada generación evaluada.
* ``summary.csv``: mejor, promedio, peor y desviación estándar por generación.
* ``best.json``: el mejor individuo de toda la corrida (genoma y pesos).
"""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

CONFIG_FILE = "config.json"
FITNESS_FILE = "fitness.csv"
SUMMARY_FILE = "summary.csv"
BEST_FILE = "best.json"
POPULATIONS_DIR = "populations"

FITNESS_COLUMNS = ("generation", "individual", "fitness")
SUMMARY_COLUMNS = ("generation", "best", "mean", "worst", "std")

COMPATIBILITY_KEYS = ("GENOME_LENGTH", "BITS_PER_WEIGHT", "WEIGHT_MIN", "WEIGHT_MAX", "POPULATION_SIZE")
"""Parámetros que deben coincidir para continuar una corrida."""


class RunStorage:
    """Lee y escribe los archivos de una corrida.

    Attributes:
        path (pathlib.Path): Carpeta de la corrida.
    """

    def __init__(self, path):
        """Envuelve una carpeta de corrida existente.

        Usar :meth:`create` para una corrida nueva y :meth:`open` para una existente.

        Args:
            path (str | pathlib.Path): Carpeta de la corrida.
        """
        self.path = Path(path)

    @classmethod
    def create(cls, results_dir, settings, seed, name=None):
        """Crea la carpeta de una corrida nueva y guarda su configuración.

        Args:
            results_dir (str | pathlib.Path): Carpeta que contiene todas las corridas.
            settings (dict): Parámetros de la corrida (ver ``config.as_dict``).
            seed (int): Semilla aleatoria de la corrida.
            name (str | None): Sufijo opcional para el nombre de la carpeta.

        Returns:
            RunStorage: La corrida creada.

        Raises:
            FileExistsError: Si ya existe una carpeta con el mismo nombre.
        """
        folder = datetime.now().strftime("%Y%m%d-%H%M%S")
        if name:
            folder = f"{folder}_{name}"
        path = Path(results_dir) / folder
        path.mkdir(parents=True, exist_ok=False)
        (path / POPULATIONS_DIR).mkdir()

        metadata = {
            "seed": int(seed),
            "created": datetime.now().isoformat(timespec="seconds"),
            "settings": settings,
        }
        (path / CONFIG_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return cls(path)

    @classmethod
    def open(cls, path):
        """Abre una corrida existente.

        Args:
            path (str | pathlib.Path): Carpeta de la corrida.

        Returns:
            RunStorage: La corrida.

        Raises:
            FileNotFoundError: Si la carpeta no existe o no contiene ``config.json``.
        """
        path = Path(path)
        if not (path / CONFIG_FILE).is_file():
            raise FileNotFoundError(f"No hay una corrida en {path.resolve()} (falta {CONFIG_FILE}).")
        return cls(path)

    @staticmethod
    def latest_run(results_dir):
        """Busca la corrida más reciente.

        Las carpetas empiezan con fecha y hora, así que la más reciente es la
        última en orden alfabético.

        Args:
            results_dir (str | pathlib.Path): Carpeta que contiene todas las corridas.

        Returns:
            pathlib.Path: Carpeta de la corrida más reciente.

        Raises:
            FileNotFoundError: Si no hay ninguna corrida.
        """
        results_dir = Path(results_dir)
        runs = sorted(
            child for child in results_dir.glob("*") if (child / CONFIG_FILE).is_file()
        ) if results_dir.is_dir() else []
        if not runs:
            raise FileNotFoundError(f"No hay corridas en {results_dir.resolve()}.")
        return runs[-1]

    @property
    def metadata(self):
        """dict: Contenido de ``config.json`` (``seed``, ``created`` y ``settings``)."""
        return json.loads((self.path / CONFIG_FILE).read_text(encoding="utf-8"))

    @property
    def seed(self):
        """int: Semilla aleatoria de la corrida."""
        return self.metadata["seed"]

    def check_compatible(self, settings):
        """Verifica que los parámetros actuales permitan continuar esta corrida.

        Args:
            settings (dict): Parámetros actuales (ver ``config.as_dict``).

        Raises:
            ValueError: Si algún parámetro de ``COMPATIBILITY_KEYS`` es distinto al
                guardado en la corrida.
        """
        saved = self.metadata["settings"]
        differences = [
            f"{key}: corrida={saved.get(key)!r}, actual={settings.get(key)!r}"
            for key in COMPATIBILITY_KEYS
            if saved.get(key) != settings.get(key)
        ]
        if differences:
            raise ValueError(
                "Los parámetros actuales no son compatibles con la corrida "
                f"{self.path.name}: " + "; ".join(differences)
            )

    def population_path(self, generation):
        """Ruta del archivo de población de una generación.

        Args:
            generation (int): Número de generación.

        Returns:
            pathlib.Path: Ruta del CSV.
        """
        return self.path / POPULATIONS_DIR / f"generation_{generation:03d}.csv"

    def save_population(self, generation, population):
        """Guarda los genomas de una generación.

        Args:
            generation (int): Número de generación.
            population (list[numpy.ndarray]): Genomas binarios.
        """
        np.savetxt(self.population_path(generation), np.asarray(population), fmt="%d", delimiter=",")

    def load_population(self, generation):
        """Carga los genomas de una generación.

        Args:
            generation (int): Número de generación.

        Returns:
            list[numpy.ndarray]: Genomas ``int8``.

        Raises:
            FileNotFoundError: Si no existe el archivo de esa generación.
        """
        path = self.population_path(generation)
        if not path.is_file():
            raise FileNotFoundError(f"No existe la población de la generación {generation}: {path.resolve()}")
        population = np.loadtxt(path, dtype=np.int8, delimiter=",", ndmin=2)
        return list(population)

    def last_generation(self):
        """Número de la última generación con población guardada.

        Returns:
            int | None: Generación más alta, o ``None`` si no hay poblaciones.
        """
        generations = [
            int(path.stem.removeprefix("generation_"))
            for path in (self.path / POPULATIONS_DIR).glob("generation_*.csv")
        ]
        return max(generations, default=None)

    def save_generation_fitness(self, generation, fitnesses):
        """Agrega el fitness de una generación a ``fitness.csv`` y ``summary.csv``.

        Args:
            generation (int): Número de generación.
            fitnesses (array_like): Fitness de cada individuo, en orden.
        """
        fitnesses = np.asarray(fitnesses, dtype=float)
        _append_rows(
            self.path / FITNESS_FILE,
            FITNESS_COLUMNS,
            [(generation, index, value) for index, value in enumerate(fitnesses)],
        )
        _append_rows(
            self.path / SUMMARY_FILE,
            SUMMARY_COLUMNS,
            [(generation, fitnesses.max(), fitnesses.mean(), fitnesses.min(), fitnesses.std())],
        )

    def discard_results_from(self, generation):
        """Borra de los CSV las filas de ``generation`` en adelante.

        Se usa al continuar una corrida que se interrumpió después de guardar el
        fitness de una generación pero antes de guardar la población siguiente,
        para no duplicar filas.

        Args:
            generation (int): Primera generación a descartar.
        """
        for name in (FITNESS_FILE, SUMMARY_FILE):
            path = self.path / name
            if not path.is_file():
                continue
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.reader(file))
            header, body = rows[0], rows[1:]
            kept = [row for row in body if int(row[0]) < generation]
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(header)
                writer.writerows(kept)

    def read_summary(self):
        """Lee ``summary.csv``.

        Returns:
            dict[str, numpy.ndarray]: Una columna por clave de ``SUMMARY_COLUMNS``.

        Raises:
            FileNotFoundError: Si todavía no hay ninguna generación evaluada.
        """
        path = self.path / SUMMARY_FILE
        if not path.is_file():
            raise FileNotFoundError(f"La corrida {self.path.name} todavía no tiene {SUMMARY_FILE}.")
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        return {
            column: np.array([float(row[column]) for row in rows])
            for column in SUMMARY_COLUMNS
        }

    def save_best(self, genome, weights, fitness, generation, individual):
        """Guarda el mejor individuo de la corrida.

        Args:
            genome (array_like): Genoma binario.
            weights (array_like): Pesos decodificados del genoma.
            fitness (float): Fitness obtenido.
            generation (int): Generación en la que se obtuvo.
            individual (int): Índice del individuo en esa generación.
        """
        data = {
            "fitness": float(fitness),
            "generation": int(generation),
            "individual": int(individual),
            "genome": "".join(str(int(bit)) for bit in np.asarray(genome)),
            "weights": [float(value) for value in np.asarray(weights)],
        }
        (self.path / BEST_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_best(self):
        """Carga el mejor individuo de la corrida.

        Returns:
            dict: Claves ``fitness``, ``generation``, ``individual``, ``genome``
            (``numpy.ndarray`` de bits) y ``weights`` (``numpy.ndarray``).

        Raises:
            FileNotFoundError: Si la corrida todavía no tiene ``best.json``.
        """
        path = self.path / BEST_FILE
        if not path.is_file():
            raise FileNotFoundError(f"La corrida {self.path.name} todavía no tiene {BEST_FILE}.")
        data = json.loads(path.read_text(encoding="utf-8"))
        data["genome"] = np.array([int(bit) for bit in data["genome"]], dtype=np.int8)
        data["weights"] = np.array(data["weights"], dtype=float)
        return data


def _append_rows(path, columns, rows):
    """Agrega filas a un CSV, escribiendo el encabezado si el archivo es nuevo."""
    is_new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(columns)
        writer.writerows(rows)
