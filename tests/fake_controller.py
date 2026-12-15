"""Sustituto mínimo del módulo ``controller`` de Webots para las pruebas.

Imita solo la parte de la API que usan los controladores del proyecto. El
supervisor falso simula a los robots: en cada paso, responde a los últimos pesos
enviados con un reporte de velocidades por robot, más un reporte viejo y un
mensaje inválido que el supervisor real debe ignorar.
"""

import json

from swarm import config
from swarm.messages import encode_velocity

REPORTED_SPEEDS = (1.0, 1.0)
"""Velocidades que reportan los robots falsos para el episodio actual."""

STALE_SPEEDS = (-5.0, 5.0)
"""Velocidades de los reportes viejos; si el supervisor no los descarta, S(t) < 1."""


class FakeField:
    """Campo de un nodo."""

    def __init__(self, value):
        self.value = value

    def getSFVec3f(self):
        return list(self.value)

    def setSFVec3f(self, value):
        self.value = list(value)

    def setSFRotation(self, value):
        self.value = list(value)

    def getSFString(self):
        return self.value


class FakeNode:
    """Nodo de un robot en el mundo."""

    def __init__(self, name):
        self.fields = {
            "translation": FakeField([0.0, 0.0, 0.0]),
            "rotation": FakeField([0.0, 0.0, 1.0, 0.0]),
            "name": FakeField(name),
        }
        self.reset_count = 0

    def getField(self, name):
        return self.fields[name]

    def resetPhysics(self):
        self.reset_count += 1


class FakeSensor:
    """Sensor con un valor fijo."""

    def __init__(self, value=0.0):
        self.value = value
        self.enabled = False

    def enable(self, timestep):
        self.enabled = True

    def getValue(self):
        return self.value


class FakeReceiver(FakeSensor):
    """Receiver con una cola de mensajes de texto."""

    def __init__(self):
        super().__init__()
        self.queue = []

    def getQueueLength(self):
        return len(self.queue)

    def getString(self):
        return self.queue[0]

    def nextPacket(self):
        self.queue.pop(0)


class FakeEmitter:
    """Emitter que guarda los mensajes enviados."""

    def __init__(self):
        self.sent = []

    def send(self, message):
        self.sent.append(message)


class FakeMotor:
    """Motor que guarda la última velocidad."""

    def __init__(self):
        self.velocity = None
        self.position = None

    def setPosition(self, position):
        self.position = position

    def setVelocity(self, velocity):
        self.velocity = velocity


class FakeLED:
    """LED."""

    def __init__(self):
        self.value = 0

    def set(self, value):
        self.value = value


class Robot:
    """Robot falso. ``max_steps`` limita cuántos pasos dura la simulación."""

    max_steps = None
    sensor_value = 2047.5

    def __init__(self):
        self.steps = 0
        self.devices = {
            config.LEFT_MOTOR_NAME: FakeMotor(),
            config.RIGHT_MOTOR_NAME: FakeMotor(),
            config.LED_NAME: FakeLED(),
            config.EMITTER_NAME: FakeEmitter(),
            config.RECEIVER_NAME: FakeReceiver(),
        }
        for name in config.DISTANCE_SENSOR_NAMES + config.LIGHT_SENSOR_NAMES:
            self.devices[name] = FakeSensor(self.sensor_value)

    def getBasicTimeStep(self):
        return 32.0

    def getName(self):
        return "e-puck(1)"

    def getDevice(self, name):
        return self.devices[name]

    def step(self, timestep):
        self.steps += 1
        if self.max_steps is not None and self.steps > self.max_steps:
            return -1
        return 0


class Supervisor(Robot):
    """Supervisor falso con seis robots que responden a los pesos enviados."""

    SIMULATION_MODE_PAUSE = 0

    def __init__(self):
        super().__init__()
        self.nodes = {
            def_name: FakeNode(f"e-puck({index})")
            for index, def_name in enumerate(config.ROBOT_DEFS, start=1)
        }
        self.mode = None
        self.physics_resets = 0

    def getFromDef(self, def_name):
        return self.nodes.get(def_name)

    def simulationResetPhysics(self):
        self.physics_resets += 1

    def simulationSetMode(self, mode):
        self.mode = mode

    def step(self, timestep):
        result = super().step(timestep)
        sent = self.devices[config.EMITTER_NAME].sent
        if sent:
            episode = json.loads(sent[-1])["episode"]
            queue = self.devices[config.RECEIVER_NAME].queue
            for node in self.nodes.values():
                name = node.getField("name").getSFString()
                queue.append(encode_velocity(name, episode, *REPORTED_SPEEDS))
                queue.append(encode_velocity(name, episode - 1, *STALE_SPEEDS))
            queue.append("esto no es JSON")
        return result
