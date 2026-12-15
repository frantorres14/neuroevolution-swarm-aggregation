"""Algoritmo genético sobre genomas binarios: selección, cruce y mutación."""

import numpy as np

from swarm import config

SELECTION_METHODS = ("tournament", "roulette")
CROSSOVER_METHODS = ("one_point", "two_point")


class GeneticAlgorithm:
    """Produce una nueva generación a partir de la actual y su fitness.

    No usa elitismo: toda la generación nueva está formada por hijos.

    Attributes:
        rng (numpy.random.Generator): Fuente de aleatoriedad de todas las operaciones.
        mutation_rate (float): Probabilidad de invertir cada bit.
        tournament_size (int): Individuos que compiten en cada torneo.
    """

    def __init__(
        self,
        rng,
        selection_method=config.SELECTION_METHOD,
        crossover_method=config.CROSSOVER_METHOD,
        mutation_rate=config.MUTATION_RATE,
        tournament_size=config.TOURNAMENT_SIZE,
    ):
        """Configura el algoritmo.

        Args:
            rng (numpy.random.Generator): Generador de números aleatorios.
            selection_method (str): ``"tournament"`` o ``"roulette"``.
            crossover_method (str): ``"one_point"`` o ``"two_point"``.
            mutation_rate (float): Probabilidad de invertir cada bit, entre 0 y 1.
            tournament_size (int): Individuos por torneo (al menos 2).

        Raises:
            ValueError: Si un método no existe o un parámetro está fuera de rango.
        """
        if selection_method not in SELECTION_METHODS:
            raise ValueError(
                f"Método de selección desconocido: {selection_method!r}. "
                f"Opciones: {SELECTION_METHODS}."
            )
        if crossover_method not in CROSSOVER_METHODS:
            raise ValueError(
                f"Método de cruce desconocido: {crossover_method!r}. "
                f"Opciones: {CROSSOVER_METHODS}."
            )
        if not 0.0 <= mutation_rate <= 1.0:
            raise ValueError(f"La tasa de mutación debe estar entre 0 y 1; es {mutation_rate}.")
        if tournament_size < 2:
            raise ValueError(f"El torneo necesita al menos 2 individuos; es {tournament_size}.")

        self.rng = rng
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self._select = {
            "tournament": self.tournament_selection,
            "roulette": self.roulette_selection,
        }[selection_method]
        self._crossover = {
            "one_point": self.one_point_crossover,
            "two_point": self.two_point_crossover,
        }[crossover_method]

    def next_generation(self, population, fitnesses):
        """Crea una generación nueva del mismo tamaño que la actual.

        Cada hijo se obtiene seleccionando dos padres distintos, cruzándolos y
        mutando el resultado.

        Args:
            population (list[numpy.ndarray]): Genomas de la generación actual.
            fitnesses (array_like): Fitness de cada genoma, en el mismo orden.

        Returns:
            list[numpy.ndarray]: Genomas de la generación nueva.

        Raises:
            ValueError: Si hay menos de 2 individuos o si ``fitnesses`` no tiene
                un valor por individuo.
        """
        fitnesses = np.asarray(fitnesses, dtype=float)
        if len(population) < 2:
            raise ValueError("Se necesitan al menos 2 individuos para cruzar.")
        if fitnesses.shape != (len(population),):
            raise ValueError(
                f"Hay {len(population)} individuos pero {fitnesses.size} valores de fitness."
            )

        offspring = []
        for _ in range(len(population)):
            first, second = self._select(fitnesses)
            child = self._crossover(population[first], population[second])
            offspring.append(self.mutate(child))
        return offspring

    def tournament_selection(self, fitnesses):
        """Elige dos padres por torneo.

        Se toman ``tournament_size`` individuos distintos al azar y se devuelven
        los dos con mayor fitness.

        Args:
            fitnesses (numpy.ndarray): Fitness de cada individuo.

        Returns:
            tuple[int, int]: Índices de los dos padres (distintos).
        """
        size = min(self.tournament_size, fitnesses.size)
        contestants = self.rng.choice(fitnesses.size, size=size, replace=False)
        ranked = contestants[np.argsort(fitnesses[contestants])[::-1]]
        return int(ranked[0]), int(ranked[1])

    def roulette_selection(self, fitnesses):
        """Elige dos padres distintos por ruleta.

        Al fitness se le resta el mínimo de la población (escalado por ventana),
        de modo que la probabilidad depende de las diferencias entre individuos y
        no de la escala del fitness; el peor individuo nunca se elige. Si menos de
        dos individuos quedan con peso mayor que 0 (por ejemplo, si todos tienen el
        mismo fitness), la selección es uniforme.

        Args:
            fitnesses (numpy.ndarray): Fitness de cada individuo.

        Returns:
            tuple[int, int]: Índices de los dos padres (distintos).
        """
        weights = fitnesses - fitnesses.min()
        if np.count_nonzero(weights) < 2:
            probabilities = None
        else:
            probabilities = weights / weights.sum()
        first, second = self.rng.choice(fitnesses.size, size=2, replace=False, p=probabilities)
        return int(first), int(second)

    def one_point_crossover(self, parent1, parent2):
        """Cruce de un punto: el inicio de un padre y el final del otro.

        Args:
            parent1 (numpy.ndarray): Genoma del primer padre.
            parent2 (numpy.ndarray): Genoma del segundo padre (mismo largo).

        Returns:
            numpy.ndarray: Genoma del hijo.
        """
        point = self.rng.integers(1, len(parent1))
        return np.concatenate((parent1[:point], parent2[point:]))

    def two_point_crossover(self, parent1, parent2):
        """Cruce de dos puntos: el tramo central viene del segundo padre.

        Args:
            parent1 (numpy.ndarray): Genoma del primer padre.
            parent2 (numpy.ndarray): Genoma del segundo padre (mismo largo).

        Returns:
            numpy.ndarray: Genoma del hijo.
        """
        first, second = np.sort(self.rng.choice(np.arange(1, len(parent1)), size=2, replace=False))
        return np.concatenate((parent1[:first], parent2[first:second], parent1[second:]))

    def mutate(self, genome):
        """Invierte cada bit de forma independiente con probabilidad ``mutation_rate``.

        Args:
            genome (numpy.ndarray): Genoma a mutar; no se modifica.

        Returns:
            numpy.ndarray: Genoma mutado, con el mismo tipo de dato.
        """
        genome = np.asarray(genome)
        flips = self.rng.random(genome.size) < self.mutation_rate
        return np.where(flips, 1 - genome, genome).astype(genome.dtype)
