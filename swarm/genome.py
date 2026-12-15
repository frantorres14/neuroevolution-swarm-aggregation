"""Creación y decodificación de genomas binarios.

Un genoma es un arreglo de bits. Cada grupo de ``BITS_PER_WEIGHT`` bits se lee
como un entero sin signo (el primer bit es el más significativo) y se escala
linealmente al intervalo ``[WEIGHT_MIN, WEIGHT_MAX]``, extremos incluidos.

Con 6 bits y el intervalo [-3, 3] hay 64 valores posibles separados por
6 / 63 ≈ 0.095. El 0 no es representable exactamente; los valores más cercanos
son ±0.048.
"""

import numpy as np

from swarm import config


def random_genome(rng, length=config.GENOME_LENGTH):
    """Crea un genoma con bits aleatorios.

    Args:
        rng (numpy.random.Generator): Generador de números aleatorios.
        length (int): Número de bits.

    Returns:
        numpy.ndarray: Arreglo ``int8`` de ceros y unos.
    """
    return rng.integers(0, 2, size=length, dtype=np.int8)


def decode_genome(
    genome,
    bits_per_weight=config.BITS_PER_WEIGHT,
    weight_min=config.WEIGHT_MIN,
    weight_max=config.WEIGHT_MAX,
):
    """Convierte un genoma binario en los pesos de la red.

    Args:
        genome (array_like): Bits del genoma (solo 0 y 1).
        bits_per_weight (int): Bits que codifican cada peso.
        weight_min (float): Valor del peso cuando todos sus bits son 0.
        weight_max (float): Valor del peso cuando todos sus bits son 1.

    Returns:
        numpy.ndarray: Arreglo ``float64`` con ``len(genome) // bits_per_weight`` pesos.

    Raises:
        ValueError: Si el genoma no es unidimensional, su largo no es múltiplo de
            ``bits_per_weight`` o contiene valores distintos de 0 y 1.
    """
    bits = np.asarray(genome)
    if bits.ndim != 1:
        raise ValueError(f"El genoma debe ser unidimensional; tiene forma {bits.shape}.")
    if bits.size % bits_per_weight != 0:
        raise ValueError(
            f"El largo del genoma ({bits.size}) no es múltiplo de {bits_per_weight} bits por peso."
        )
    if not np.isin(bits, (0, 1)).all():
        raise ValueError("El genoma solo puede contener 0 y 1.")

    powers = 2 ** np.arange(bits_per_weight - 1, -1, -1)
    integers = bits.reshape(-1, bits_per_weight).astype(np.int64) @ powers
    max_integer = 2**bits_per_weight - 1
    return weight_min + (weight_max - weight_min) * integers / max_integer
