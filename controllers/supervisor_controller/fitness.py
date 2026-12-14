import numpy as np

def calcular_fitness(list_coord_sbots, list_vel_sbots):
    """
    Calcula el valor de fitness para un genotipo dado, basado en la distancia entre los sbots.
    
    Parameters:
    list_coord_sbots (list): Lista de listas de tuplas que son lascoordenadas de los sbots en la simulación.
    Cada sublista contiene las coordenadas (x, y) de un sbot en un tiempo determinado.
    La longitud de la lista es el número de sbots y la longitud de cada sublista es el número de tiempos.
    list_vel_sbots (list): Lista de listas de tuplas que son las velocidades de los sbots en la simulación. 
    
    Returns:
    float: Valor de fitness para ese genetipo (todos los sbots tienen el mismo genotipo)
    """
    r_bot = 0.08  # Radio del sbot
    n = len(list_coord_sbots)  # Número de sbots
    r_dist = r_bot/(np.sin(np.pi/n))  # Distancia entre los sbots (radio de la esfera que los contiene)
    R_dist = r_dist * 2  # Distancia entre los sbots (diámetro de la esfera que los contiene)

    def dist_euclidiana(coord1, coord2):
        """Calcula la distancia euclidiana entre dos coordenadas."""
        return np.sqrt((coord1[0] - coord2[0])**2 + (coord1[1] - coord2[1])**2)
    
    # Función auxiliar que calcula la distancia de cada sbot al centroide del resto de los sbots en cada tiempo
    def distance_to_centroid(list_coord_sbots):
        """Toma la lista de coordenadas de los sbots y retorna una lista de distancias al centroide."""
        centroid_coord = []
        n_bots = len(list_coord_sbots)
        # Calcular el centroide de los sbots en cada tiempo
        for i in range(len(list_coord_sbots[0])):
            x_coords = [coord[i][0] for coord in list_coord_sbots]
            y_coords = [coord[i][1] for coord in list_coord_sbots]
            
            centroid_coord.append((sum(x_coords)/n_bots, sum(y_coords)/n_bots))
        
        dist_to_cent = []
        for j in range(len(list_coord_sbots)):
            distancias_bots = [dist_euclidiana(list_coord_sbots[j][i], centroid_coord[i]) for i in range(len(list_coord_sbots[j]))]
            dist_to_cent.append(distancias_bots)
        return dist_to_cent

    def D(list_coord_sbots):
        dist_to_cent = distance_to_centroid(list_coord_sbots)
        D_bots = []
        D_t = []
        for list_dist_bot_i in dist_to_cent:
            D_bots_t = []
            for dist_t in list_dist_bot_i:
    
                if dist_t < r_dist:
                    valor = 1
                elif r_dist <= dist_t <= R_dist:
                    valor = (R_dist - dist_t)/(R_dist - r_dist)
                else:
                    valor = 0
                D_bots_t.append(valor)
            D_bots.append(D_bots_t)
        
        for j in range(len(D_bots[0])):
            d_t = 0
            for i in range(len(D_bots)):
                d_t += D_bots[i][j]
            D_t.append(d_t)
        
        return D_t

    def S(list_vel_sbots):
        sm = 2*6.28
        s_t = []
        for i in range(len(list_vel_sbots[0])):
            # Diferencia |izq - der| de las velocidades de las ruedas de cada sbot en el tiempo i
            dif_vel = [abs(vel[i][0] - vel[i][1]) for vel in list_vel_sbots]
            s_i = 0
            for dif in dif_vel:
                s_i += 1 - (dif/sm)
            s_i = s_i/len(dif_vel)
            s_t.append(s_i)
            
        return s_t
        

    D_t = D(list_coord_sbots)
    S_t = S(list_vel_sbots)
    # Calcular el producto punto de D_t y S_t (componente a componente)
    fitness_values = [d * s for d, s in zip(D_t, S_t)]
        
    # El fitness final es la suma de todos los valores
    fitness_final = sum(fitness_values) / len(fitness_values)

    return fitness_final




"""
distancias = [[(1,1), (1,1), (1,1)], [(1,2), (1,2), (1,2)], [(2,2), (2,2), (2,2)], [(2,1), (2,1), (2,1)]]
velocidades = distancias.copy()
fitness = calcular_fitness(distancias, velocidades)
print(fitness)"""

