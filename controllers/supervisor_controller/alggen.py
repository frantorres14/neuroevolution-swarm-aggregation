import numpy as np
import random

class GeneticAlgorithm:
    def __init__(self, population_fitness_genes):
        """
        Inicializa el algoritmo genético con una lista de individuos.
        
        Parameters:
        population (list): Una lista de diccionarios con las siguientes claves:
        - 'fitness': El valor de fitness de cada individuo.
        - 'genes': Una lista de bits con longitud 312.
        """
        self.population = population_fitness_genes  
        
    def ordenar_poblacion(self):
        """
        Ordena la población de individuos por su fitness.
        """
        self.population = sorted(self.population, key=lambda individuo: individuo['fitness'], reverse=True)
        return self.population
    
    def seleccion_ruleta(self):
        """
        Selecciona dos individuos distintos de la población utilizando el método de la ruleta.

        Al fitness se le resta el mínimo de la población (escalado por ventana) para que
        la probabilidad dependa de las diferencias entre individuos y no de la escala del
        fitness. Si menos de dos individuos quedan con peso mayor que 0 (por ejemplo, si
        todos tienen el mismo fitness), se selecciona con probabilidad uniforme.
        """
        fitness = np.array([individuo['fitness'] for individuo in self.population], dtype=float)
        pesos = fitness - fitness.min()

        if np.count_nonzero(pesos) < 2:
            probabilidades = None  # selección uniforme
        else:
            probabilidades = pesos / pesos.sum()

        indices = np.random.choice(len(self.population), 2, p=probabilidades, replace=False)
        return [self.population[i] for i in indices]
    
    def seleccion_torneo(self, n=5):
        """
        Selecciona dos individuos de la población utilizando el método del torneo.
        
        Parameters:
        n (int): El número de individuos a seleccionar aleatoriamente para el torneo.
        """
        seleccionados = np.random.choice(self.population, n, replace=False)
        seleccionados = sorted(seleccionados, key=lambda individuo: individuo['fitness'], reverse=True)
        return seleccionados[:2]
    
    def cruce_un_punto(self, padre1, padre2):
        """
        Realiza el cruce de un punto entre dos padres."
        """
        punto_cruce = np.random.randint(1, 312)
        hijo = np.concatenate((padre1['genes'][:punto_cruce], padre2['genes'][punto_cruce:]))
        return hijo
    
    def cruce_dos_puntos(self, padre1, padre2):
        """
        Realiza el cruce de dos puntos entre dos padres."
        """
        punto_cruce1, punto_cruce2 = sorted(random.sample(range(1,312), 2))
        
        hijo = np.concatenate((padre1['genes'][:punto_cruce1], padre2['genes'][punto_cruce1:punto_cruce2], padre1['genes'][punto_cruce2:]))
        return hijo
    
    def mutacion(self, genes, probabilidad):
        """
        Invierte cada bit del genoma de forma independiente con la probabilidad dada.
        """
        genes = np.asarray(genes)
        mascara = np.random.rand(len(genes)) < probabilidad
        return np.where(mascara, 1 - genes, genes).astype(genes.dtype)

    def evolucion(self, metodo_seleccion='torneo', metodo_cruce='dos_puntos', probabilidad_mutacion=1/312):
        """
        Realiza una generación de evolución de la población."""
        nueva_poblacion = []
        
        if metodo_seleccion == 'ruleta':
            seleccion = self.seleccion_ruleta
        elif metodo_seleccion == 'torneo':
            seleccion = self.seleccion_torneo
        else:
            raise ValueError("Método de selección no válido")
        
        if metodo_cruce == 'un_punto':
            cruce = self.cruce_un_punto
        elif metodo_cruce == 'dos_puntos':
            cruce = self.cruce_dos_puntos
        else:
            raise ValueError("Método de cruce no válido")
        
        for _ in range(len(self.population)):
            padre1, padre2 = seleccion()
            hijo = cruce(padre1, padre2)
            hijo= self.mutacion(hijo, probabilidad_mutacion)            
            nueva_poblacion.append(hijo)
        
        return nueva_poblacion

# Example usage
"""# Generate a random population of 10 individuals
population = [{'fitness': np.random.rand(), 'genes': np.random.randint(0, 2, 312)} for _ in range(10)]
ga = GeneticAlgorithm(population)

poblacion = ga.evolucion()
print(poblacion)
"""