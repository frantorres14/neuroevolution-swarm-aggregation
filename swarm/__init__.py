"""Código compartido por los controladores de Webots, los scripts y las pruebas.

Módulos:
    config: todos los parámetros del proyecto.
    genome: creación y decodificación de genomas binarios.
    neural_network: red neuronal feed-forward que controla cada robot.
    genetic_algorithm: selección, cruce y mutación.
    fitness: función de aptitud de la agregación.
    messages: formato de los mensajes entre supervisor y robots (Emitter/Receiver).
    storage: carpetas de resultados por corrida.

Ninguno de estos módulos importa el módulo ``controller`` de Webots, así que se
pueden usar y probar fuera del simulador.
"""
