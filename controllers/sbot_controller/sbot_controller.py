"""Controlador de los s-bots (e-puck).

Los seis robots del mundo usan este mismo controlador. Cada robot:

1. Espera a que el supervisor le envíe por radio (Receiver) los pesos de su red.
2. En cada paso lee sus 16 sensores, los normaliza a [0, 1] y calcula con la red
   las velocidades de sus ruedas.
3. Reporta esas velocidades al supervisor por radio (Emitter).

Mientras no ha recibido pesos, el robot permanece detenido.
"""

import sys
from pathlib import Path

# Permite importar el paquete compartido ``swarm`` desde la raíz del proyecto.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from controller import Robot  # noqa: E402

from swarm import config  # noqa: E402
from swarm.messages import MessageError, decode_weights, encode_velocity  # noqa: E402
from swarm.neural_network import NeuralNetwork  # noqa: E402


class SbotController:
    """Controla un e-puck con una red neuronal recibida del supervisor.

    Attributes:
        robot (controller.Robot): Interfaz con el robot de Webots.
        timestep (int): Paso de simulación (ms).
        name (str): Nombre del robot en el mundo; identifica sus reportes.
        network (NeuralNetwork | None): Red actual; ``None`` hasta recibir pesos.
        episode (int | None): Episodio de los pesos actuales.
    """

    def __init__(self):
        """Inicializa sensores, motores, LED y radio."""
        self.robot = Robot()
        self.timestep = int(self.robot.getBasicTimeStep())
        self.name = self.robot.getName()

        self.distance_sensors = [self._enable_device(name) for name in config.DISTANCE_SENSOR_NAMES]
        self.light_sensors = [self._enable_device(name) for name in config.LIGHT_SENSOR_NAMES]

        # El LED encendido es la fuente de luz que detectan los demás robots.
        self.robot.getDevice(config.LED_NAME).set(1)

        self.left_motor = self.robot.getDevice(config.LEFT_MOTOR_NAME)
        self.right_motor = self.robot.getDevice(config.RIGHT_MOTOR_NAME)
        for motor in (self.left_motor, self.right_motor):
            motor.setPosition(float("inf"))  # control por velocidad
            motor.setVelocity(0.0)

        self.receiver = self._enable_device(config.RECEIVER_NAME)
        self.emitter = self.robot.getDevice(config.EMITTER_NAME)

        self.network = None
        self.episode = None

    def _enable_device(self, name):
        """Obtiene un sensor por nombre y lo habilita con el paso de simulación.

        Args:
            name (str): Nombre del dispositivo en el mundo.

        Returns:
            controller.Device: El dispositivo habilitado.
        """
        device = self.robot.getDevice(name)
        device.enable(self.timestep)
        return device

    def read_sensors(self):
        """Lee los sensores y los normaliza a [0, 1].

        Returns:
            numpy.ndarray: 8 lecturas de proximidad seguidas de 8 de luz.
        """
        distances = np.array([sensor.getValue() for sensor in self.distance_sensors])
        lights = np.array([sensor.getValue() for sensor in self.light_sensors])
        inputs = np.concatenate((
            distances / config.DISTANCE_SENSOR_MAX,
            lights / config.LIGHT_SENSOR_MAX,
        ))
        return np.clip(inputs, 0.0, 1.0)

    def process_messages(self):
        """Lee los mensajes pendientes y adopta los pesos más recientes.

        Los mensajes mal formados se ignoran con un aviso en la consola, en lugar
        de detener el controlador.
        """
        while self.receiver.getQueueLength() > 0:
            message = self.receiver.getString()
            self.receiver.nextPacket()
            try:
                episode, weights = decode_weights(message)
            except MessageError as error:
                print(f"[{self.name}] Mensaje de pesos ignorado: {error}", file=sys.stderr)
                continue
            self.network = NeuralNetwork(weights)
            self.episode = episode

    def compute_speeds(self):
        """Calcula las velocidades de las ruedas con la red actual.

        Returns:
            tuple[float, float]: Velocidades izquierda y derecha (rad/s); ambas 0
            si todavía no hay red.
        """
        if self.network is None:
            return 0.0, 0.0
        left, right = self.network.feedforward(self.read_sensors()) * config.MAX_SPEED
        return float(left), float(right)

    def run(self):
        """Bucle principal: se ejecuta hasta que Webots detiene el controlador."""
        while self.robot.step(self.timestep) != -1:
            self.process_messages()
            left, right = self.compute_speeds()
            self.left_motor.setVelocity(left)
            self.right_motor.setVelocity(right)
            if self.episode is not None:
                self.emitter.send(encode_velocity(self.name, self.episode, left, right))


if __name__ == "__main__":
    SbotController().run()
