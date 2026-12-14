from controller import Robot, Motor, DistanceSensor
from nn import NeuralNetwork
import numpy as np

DISTANCE_SENSORS_NUMBER = 8
LIGHT_SENSORS_NUMBER = 8
MAX_SPEED = 6.28

class EpuckSbotController:
    def __init__(self):
        self.sbot = Robot()
        self.time_step = int(self.sbot.getBasicTimeStep()) # Tiempo de paso del robot

        # Esperar hasta que customData tenga un valor válido
        while not self.sbot.getCustomData():
            self.sbot.step(self.time_step) # Esperar un paso
            
        self.customData = self.sbot.getCustomData()
        genes = self.customData[5:]
        self.genes = self.load_genes(genes)

        # Inicializar sensores y actuadores
        self.distance_sensors = [self.sbot.getDevice(f'ps{i}') for i in range(DISTANCE_SENSORS_NUMBER)]
        self.light_sensors = [self.sbot.getDevice(f'ls{i}') for i in range(LIGHT_SENSORS_NUMBER)]
        self.luz = self.sbot.getDevice(f'led8') 
        
        for sensor in self.distance_sensors + self.light_sensors:
            sensor.enable(self.time_step)

        self.luz.set(1) 

        self.left_motor = self.sbot.getDevice('left wheel motor')
        self.right_motor = self.sbot.getDevice('right wheel motor')
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

    def load_genes(self, customData):
        """Carga los genes desde el Supervisor o genera aleatorios si no hay datos."""
        # Leer los genes desde customData
        if customData and all(bit in ("0", "1") for bit in customData.split(",")): # Verificar si customData es válido y 
            # Convertir la cadena de customData a una lista de bits
            genes = [int(bit) for bit in customData.split(",")]            
        else:
            print(2)
        return genes

    def read_sensors(self):
        """Lee los valores de los sensores y los normaliza."""
        ps_values = np.array([sensor.getValue() for sensor in self.distance_sensors]) / 1000 * MAX_SPEED
        ls_values = np.array([sensor.getValue() for sensor in self.light_sensors]) / 5000 * MAX_SPEED
        return np.concatenate((ps_values, ls_values))

    def run(self):
        # Crear la red neuronal inicial con los genes cargados
        self.nn = NeuralNetwork(self.genes)

        while self.sbot.step(self.time_step) != -1: #mientras el robot esté activo
            # Verificar si el customData ha cambiado, esto indica que el Supervisor ha cambiado los genes
            bandera = self.sbot.getCustomData()[:5]
            if bandera == "genes":
                # Actualizar el customData y los genes
                self.customData = self.sbot.getCustomData()
                self.genes = self.load_genes(self.customData[5:])
                
                # Reinicializar la red neuronal con los nuevos genes
                self.nn = NeuralNetwork(self.genes)

            # Leer los sensores y calcular la salida de la red neuronal
            sensor_inputs = self.read_sensors()
            output = self.nn.feedforward(sensor_inputs)

            # Establecer las velocidades de los motores
            left_speed = output[0] * MAX_SPEED
            right_speed = output[1] * MAX_SPEED 
            self.left_motor.setVelocity(left_speed)
            self.right_motor.setVelocity(right_speed)
            # Escribir en customData la velocidad de los motores
            self.sbot.setCustomData(f"velocidad:{left_speed}, {right_speed}")

if __name__ == '__main__':
    controller = EpuckSbotController()
    controller.run()