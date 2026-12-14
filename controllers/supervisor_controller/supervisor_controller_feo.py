from controller import Supervisor
import numpy as np
import fitness
import alggen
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

N_individuos = 50
generacion_actual = 0
N_generaciones = 50

lista_posiciones_inicio = [[-0.20, 0.20, 0], [0, 0.20, 0], [0.2, 0.2, 0], [-0.2, 0, 0], [0.2, 0, 0], [-0.2, -0.2, 0], [0, -0.2, 0], [0.2, -0.2, 0]]


def simulation():
    # Reiniciar el tiempo de simulación
    simulation_time = 0  # Tiempo acumulado de simulación en milisegundos
    simulation_duration = 120000  # Duración total de la simulación en milisegundos (2 minutos)

    sbot1_pos_list = []
    sbot2_pos_list = []
    sbot3_pos_list = []
    sbot4_pos_list = []
    sbot5_pos_list = []
    sbot6_pos_list = []

    # Bucle de simulación
    while robot.step(timestep) != -1 and simulation_time < simulation_duration:
        # Obtener las posiciones actuales de los robots
        sbot1_pos = sbot1_translation_field.getSFVec3f()
        sbot2_pos = sbot2_translation_field.getSFVec3f()
        sbot3_pos = sbot3_translation_field.getSFVec3f()
        sbot4_pos = sbot4_translation_field.getSFVec3f()
        sbot5_pos = sbot5_translation_field.getSFVec3f()
        sbot6_pos = sbot6_translation_field.getSFVec3f()

        sbot1_pos_list.append(sbot1_pos)
        sbot2_pos_list.append(sbot2_pos)
        sbot3_pos_list.append(sbot3_pos)
        sbot4_pos_list.append(sbot4_pos)
        sbot5_pos_list.append(sbot5_pos)
        sbot6_pos_list.append(sbot6_pos)

        # Incrementar el tiempo de simulación
        simulation_time += timestep

    return sbot1_pos_list, sbot2_pos_list, sbot3_pos_list, sbot4_pos_list, sbot5_pos_list, sbot6_pos_list


if generacion_actual == 0:
    # Generar poblaciones iniciales para sbots
    population_sbot1 = [np.random.randint(0, 2, 312) for _ in range(N_individuos)]
    population_sbot2 = [np.random.randint(0, 2, 312) for _ in range(N_individuos)]
    population_sbot3 = [np.random.randint(0, 2, 312) for _ in range(N_individuos)]
    population_sbot4 = [np.random.randint(0, 2, 312) for _ in range(N_individuos)]
    population_sbot5 = [np.random.randint(0, 2, 312) for _ in range(N_individuos)]
    population_sbot6 = [np.random.randint(0, 2, 312) for _ in range(N_individuos)]
else:   
    # Cargar poblaciones de archivos
    population_sbot1, population_sbot2, population_sbot3, population_sbot4, population_sbot5, population_sbot6 = tools.cargar_poblacion(generacion_actual, N_individuos)

# Iniciar simulación
for generacion in range(generacion_actual, N_generaciones):
    pob_fit_gen_sbot1 = []
    pob_fit_gen_sbot2 = []
    pob_fit_gen_sbot3 = []
    pob_fit_gen_sbot4 = []
    pob_fit_gen_sbot5 = []
    pob_fit_gen_sbot6 = []
    #print(f"Generación {generacion+1}/{N_generaciones}")
    i = 1
    for (presa, depredador) in zip(population_sbot1, population_sbot2, population_sbot3, population_sbot4, population_sbot5, population_sbot6):
        # Posición aleatoria de la presa
        robot.simulationResetPhysics()
        indices = np.random.choice(len(lista_posiciones_inicio), 2, replace=False)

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

        # Pasar los genes a los robots usando customData
        sbot1_node.getField("customData").setSFString(",".join(map(str, presa)))
        sbot2_node.getField("customData").setSFString(",".join(map(str, presa)))
        sbot3_node.getField("customData").setSFString(",".join(map(str, presa)))
        sbot4_node.getField("customData").setSFString(",".join(map(str, presa)))
        sbot5_node.getField("customData").setSFString(",".join(map(str, presa)))
        sbot6_node.getField("customData").setSFString(",".join(map(str, presa)))

        # Iniciar simulación
        print(f"Simulación {generacion+1}-{i}")
        list_coord_sbot1, list_coord_sbot2, list_coord_sbot3, list_coord_sbot4, list_coord_sbot5, list_coord_sbot6 = simulation()
        
        '''# Calcular fitness
        fitness_presa, fitness_depredador = fitness.calcular_fitness(list_coord_presa, list_coord_depredador)
        fitness_presa = fitness_presa*tiempo_final_presa/1000
        fitness_depredador = fitness_depredador*tiempo_final_depredador
        print(f"    Fitness presa: {fitness_presa}")
        print(f"    Fitness depredador: {fitness_depredador}")
        
        pob_fit_gen_sbot1.append({'fitness': fitness_presa, 'genes': presa})
        pob_fit_gen_depredador.append({'fitness': fitness_depredador, 'genes': depredador})
        i += 1

    
    # Crear algoritmos genéticos
    alggen_presa = alggen.GeneticAlgorithm(pob_fit_gen_sbot1)
    alggen_depredador = alggen.GeneticAlgorithm(pob_fit_gen_depredador)

    # Evolucionar poblaciones
    population_presa = alggen_presa.evolucion()
    population_depredador = alggen_depredador.evolucion()

    # Guardar poblaciones
    tools.guardar_poblacion(generacion+1, population_presa, population_depredador)'''
