"""Red neuronal feed-forward que controla cada robot."""

import numpy as np

from swarm import config


def parameter_count(input_size, hidden_size, output_size):
    """Calcula cuántos pesos y sesgos tiene una red con una capa oculta.

    Args:
        input_size (int): Neuronas de entrada.
        hidden_size (int): Neuronas ocultas.
        output_size (int): Neuronas de salida.

    Returns:
        int: Total de parámetros.
    """
    return input_size * hidden_size + hidden_size + hidden_size * output_size + output_size


class NeuralNetwork:
    """Red con una capa oculta y activación tanh en ambas capas.

    Los parámetros se leen de un vector plano en este orden: pesos
    entrada→oculta (por filas), sesgos ocultos, pesos oculta→salida (por filas)
    y sesgos de salida.

    Attributes:
        input_hidden_weights (numpy.ndarray): Matriz ``(input_size, hidden_size)``.
        hidden_bias (numpy.ndarray): Vector ``(hidden_size,)``.
        hidden_output_weights (numpy.ndarray): Matriz ``(hidden_size, output_size)``.
        output_bias (numpy.ndarray): Vector ``(output_size,)``.
    """

    def __init__(
        self,
        weights,
        input_size=config.INPUT_SIZE,
        hidden_size=config.HIDDEN_SIZE,
        output_size=config.OUTPUT_SIZE,
    ):
        """Crea la red a partir de un vector de parámetros.

        Args:
            weights (array_like): Vector plano de pesos y sesgos.
            input_size (int): Neuronas de entrada.
            hidden_size (int): Neuronas ocultas.
            output_size (int): Neuronas de salida.

        Raises:
            ValueError: Si ``weights`` no tiene exactamente
                ``parameter_count(input_size, hidden_size, output_size)`` valores.
        """
        weights = np.asarray(weights, dtype=float)
        expected = parameter_count(input_size, hidden_size, output_size)
        if weights.shape != (expected,):
            raise ValueError(
                f"Se esperaban {expected} pesos para una red {input_size}-{hidden_size}-"
                f"{output_size}; se recibieron {weights.size}."
            )

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        shapes = [
            (input_size, hidden_size),
            (hidden_size,),
            (hidden_size, output_size),
            (output_size,),
        ]
        parts = []
        start = 0
        for shape in shapes:
            size = int(np.prod(shape))
            parts.append(weights[start:start + size].reshape(shape))
            start += size

        (
            self.input_hidden_weights,
            self.hidden_bias,
            self.hidden_output_weights,
            self.output_bias,
        ) = parts

    def feedforward(self, inputs):
        """Calcula la salida de la red.

        Args:
            inputs (array_like): Vector de ``input_size`` entradas.

        Returns:
            numpy.ndarray: Vector de ``output_size`` salidas en (-1, 1).

        Raises:
            ValueError: Si ``inputs`` no tiene ``input_size`` valores.
        """
        inputs = np.asarray(inputs, dtype=float)
        if inputs.shape != (self.input_size,):
            raise ValueError(
                f"Se esperaban {self.input_size} entradas; se recibieron {inputs.size}."
            )
        hidden = np.tanh(inputs @ self.input_hidden_weights + self.hidden_bias)
        return np.tanh(hidden @ self.hidden_output_weights + self.output_bias)
