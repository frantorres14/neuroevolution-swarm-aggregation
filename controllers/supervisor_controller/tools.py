import os
import numpy as np

def guardar_poblacion(generacion, population, directorio="resultados"):
    """
    Guarda la población en archivos CSV.
    
    Parameters:
    generacion (int): Número de la generación actual.
    population (list): Lista de genes.
    directorio (str): Directorio donde se guardarán los archivos.
    """
    # Crear directorio si no existe
    if not os.path.exists(directorio):
        os.makedirs(directorio)
    
    # Convertir listas de arrays a arrays 2D
    population_array = np.array(population)
    
    # Guardar población como CSV
    np.savetxt(f"{directorio}/gen_{generacion}.csv", population_array, fmt='%d', delimiter=',')
    

def cargar_poblacion(generacion, N_individuos, directorio="resultados"):
    """
    Carga la población desde archivos CSV.
    
    Parameters:
    generacion (int): Número de la generación a cargar.
    N_individuos (int): Número de individuos esperados.
    directorio (str): Directorio donde están los archivos.
    
    Returns:
    list: Una lista de genes en forma de arrays

    Raises:
    FileNotFoundError: Si no existe el archivo de esa generación.
    """
    archivo = f"{directorio}/gen_{generacion}.csv"
    if not os.path.exists(archivo):
        raise FileNotFoundError(
            f"No se encontró la población de la generación {generacion}: "
            f"{os.path.abspath(archivo)}. Revisa el valor de generacion_actual."
        )

    # Cargar población
    population = np.loadtxt(archivo, dtype=np.int8, delimiter=',')

    # Reshape si es necesario (si solo hay un individuo)
    if population.ndim == 1:
        population = population.reshape(1, -1)

    # Verificar que se cargó el número correcto de individuos
    if len(population) != N_individuos:
        print("Advertencia: El número de individuos cargados no coincide con el esperado")

    # Convertir a lista de arrays
    population_list = [population[i] for i in range(len(population))]

    return population_list