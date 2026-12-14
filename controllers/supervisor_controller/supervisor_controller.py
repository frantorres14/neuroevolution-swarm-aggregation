"""supervisor_controller controller."""

from controller import Supervisor
import fitness
from alggen import GeneticAlgorithm
import numpy as np
import tools
 
# create the Robot instance.
robot = Supervisor()

# get the time step of the current world.
timestep = int(robot.getBasicTimeStep())

sbot1_node = robot.getFromDef("SBOT1")
sbot1_translation_field = sbot1_node.getField("translation")

sbot2_node = robot.getFromDef("SBOT2")
sbot2_translation_field = sbot2_node.getField("translation")

sbot3_node = robot.getFromDef("SBOT3")
sbot3_translation_field = sbot3_node.getField("translation")

sbot4_node = robot.getFromDef("SBOT4")
sbot4_translation_field = sbot4_node.getField("translation")

sbot5_node = robot.getFromDef("SBOT5")
sbot5_translation_field = sbot5_node.getField("translation")

sbot6_node = robot.getFromDef("SBOT6")
sbot6_translation_field = sbot6_node.getField("translation")



N_individuos = 20
generacion_actual = 0
N_generaciones = 50

lista_posiciones_inicio = [[-0.60, 0.60, 0], [-0.20, 0.60, 0], [0.20, 0.60, 0], [0.60, 0.60, 0], 
                           [-0.60, 0.20, 0], [-0.20, 0.20, 0], [0.20, 0.20, 0], [0.60, 0.20, 0], 
                           [-0.60, -0.20, 0], [-0.20, -0.20, 0], [0.20, -0.20, 0], [0.60, -0.20, 0], 
                           [-0.60, -0.60, 0], [-0.20, -0.60, 0], [0.20, -0.60, 0], [0.60, -0.60, 0]]


def string_to_float_tuple(velocity_string):
    # Eliminar espacios en blanco y dividir por la coma
    values = velocity_string.strip().split(',')
    # Convertir cada parte a float
    return (float(values[0]), float(values[1]))

def simulation():
    # Reiniciar el tiempo de simulación
    simulation_time = 0  # Tiempo acumulado de simulación en milisegundos
    log_interval = 5000  # Intervalo de registro en milisegundos (5 segundos)
    simulation_duration = 90000  # Duración total de la simulación en milisegundos (1.5 minutos)
    next_log_time = log_interval  # Tiempo de registro de la siguiente posición
        # Reiniciar las posiciones de los bots
    sbot1_position = []
    sbot2_position = []
    sbot3_position = []
    sbot4_position = []
    sbot5_position = []
    sbot6_position = []

    sbot1_velocity = []
    sbot2_velocity = []
    sbot3_velocity = []
    sbot4_velocity = []
    sbot5_velocity = []
    sbot6_velocity = []


    # Bucle de simulación
    while robot.step(timestep) != -1 and simulation_time < simulation_duration:
        # Registrar posiciones cada 5 segundos
        if simulation_time >= next_log_time:
            next_log_time += log_interval
            sbot1_position.append(sbot1_translation_field.getSFVec3f())
            sbot2_position.append(sbot2_translation_field.getSFVec3f())
            sbot3_position.append(sbot3_translation_field.getSFVec3f())
            sbot4_position.append(sbot4_translation_field.getSFVec3f())
            sbot5_position.append(sbot5_translation_field.getSFVec3f())
            sbot6_position.append(sbot6_translation_field.getSFVec3f())

            # Aquí se deberían de guardar las velocidades de los robots
            vel_str_1 = sbot1_node.getField("customData").getSFString()[10:]
            sbot1_velocity.append(string_to_float_tuple(vel_str_1))
            vel_str_2 = sbot2_node.getField("customData").getSFString()[10:]
            sbot2_velocity.append(string_to_float_tuple(vel_str_2))
            vel_str_3 = sbot3_node.getField("customData").getSFString()[10:]
            sbot3_velocity.append(string_to_float_tuple(vel_str_3))
            vel_str_4 = sbot4_node.getField("customData").getSFString()[10:]
            sbot4_velocity.append(string_to_float_tuple(vel_str_4))
            vel_str_5 = sbot5_node.getField("customData").getSFString()[10:]
            sbot5_velocity.append(string_to_float_tuple(vel_str_5))
            vel_str_6 = sbot6_node.getField("customData").getSFString()[10:]
            sbot6_velocity.append(string_to_float_tuple(vel_str_6))
            
        # Incrementar el tiempo de simulación
        simulation_time += timestep

    list_sbot_positions = [sbot1_position, sbot2_position, sbot3_position, sbot4_position, sbot5_position, sbot6_position]
    list_vel_sbots = [sbot1_velocity, sbot2_velocity, sbot3_velocity, sbot4_velocity, sbot5_velocity, sbot6_velocity]
    # Retornar las posiciones registradas
    return list_sbot_positions, list_vel_sbots


if generacion_actual == 0:
    # Generar poblaciones iniciales para sbots
    poblacion = [np.random.randint(0, 2, 312) for _ in range(N_individuos)] 

else:   
    # Cargar poblaciones de archivos
    poblacion = tools.cargar_poblacion(generacion_actual, N_individuos)

# Iniciar simulación
for generacion in range(generacion_actual, N_generaciones):
    pob_fit_gen = []
    print(f"Generación {generacion+1}/{N_generaciones}")
    i = 1
    for genes in poblacion:
        robot.simulationResetPhysics()

        # Pasar los genes a los robots usando customData
        sbot1_node.getField("customData").setSFString("genes" + ",".join(map(str, genes)))
        sbot2_node.getField("customData").setSFString("genes" + ",".join(map(str, genes)))
        sbot3_node.getField("customData").setSFString("genes" + ",".join(map(str, genes)))
        sbot4_node.getField("customData").setSFString("genes" + ",".join(map(str, genes)))
        sbot5_node.getField("customData").setSFString("genes" + ",".join(map(str, genes)))
        sbot6_node.getField("customData").setSFString("genes" + ",".join(map(str, genes)))
        
        indices = np.random.choice(len(lista_posiciones_inicio), 6, replace=False)

        sbot1_translation_field.setSFVec3f(lista_posiciones_inicio[indices[0]])
        sbot2_translation_field.setSFVec3f(lista_posiciones_inicio[indices[1]])
        sbot3_translation_field.setSFVec3f(lista_posiciones_inicio[indices[2]])
        sbot4_translation_field.setSFVec3f(lista_posiciones_inicio[indices[3]])
        sbot5_translation_field.setSFVec3f(lista_posiciones_inicio[indices[4]])
        sbot6_translation_field.setSFVec3f(lista_posiciones_inicio[indices[5]])

        # reestablecer la rotación de los robots por si se han movido
        sbot1_node.getField("rotation").setSFRotation([0, 0, 1, np.random.uniform(0, 2*np.pi)])
        sbot2_node.getField("rotation").setSFRotation([0, 0, 1, np.random.uniform(0, 2*np.pi)])
        sbot3_node.getField("rotation").setSFRotation([0, 0, 1, np.random.uniform(0, 2*np.pi)])
        sbot4_node.getField("rotation").setSFRotation([0, 0, 1, np.random.uniform(0, 2*np.pi)])
        sbot5_node.getField("rotation").setSFRotation([0, 0, 1, np.random.uniform(0, 2*np.pi)])
        sbot6_node.getField("rotation").setSFRotation([0, 0, 1, np.random.uniform(0, 2*np.pi)])


        # Iniciar simulación
        print(f"    Simulación {i}")
        list_coord_sbots,list_vel_sbots = simulation()
        
        # Calcular fitness
        fitness_value = fitness.calcular_fitness(list_coord_sbots, list_vel_sbots)
        print(f"    Fitness: {fitness_value}")
        pob_fit_gen.append({'fitness': fitness_value, 'genes': genes})
        i += 1


    # Crear algoritmos genéticos
    alggenetico= GeneticAlgorithm(pob_fit_gen)
    
    # Evolucionar poblaciones
    poblacion = alggenetico.evolucion()

    # Guardar poblaciones
    tools.guardar_poblacion(generacion+1, poblacion)
