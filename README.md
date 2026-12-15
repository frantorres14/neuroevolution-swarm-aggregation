# Agregación de s-bots con algoritmos genéticos

Proyecto de robótica evolutiva en [Webots](https://cyberbotics.com/): un algoritmo
genético evoluciona la red neuronal que controla a seis robots e-puck para que,
partiendo de posiciones aleatorias en una arena, **se reúnan en un solo grupo**.
Nadie programa el comportamiento a mano: la evolución lo encuentra.

Proyecto de la materia de Robótica Cognitiva de la licenciatura en Inteligencia Artificial, basado en el trabajo de Dorigo et al.
(2004) sobre el *swarm-bot* ([referencia](#referencia)).

<p align="center">
  <img src="docs/images/epucks_agregados.jpg" alt="Seis e-puck agrupados en la arena, iluminados por sus LED rojos" width="720">
</p>

## Contenido

- [Contexto: swarm-bots y agregación](#contexto-swarm-bots-y-agregación)
- [Cómo funciona](#cómo-funciona)
- [Los e-puck](#los-e-puck)
- [La red neuronal](#la-red-neuronal)
- [El genoma](#el-genoma)
- [El algoritmo genético](#el-algoritmo-genético)
- [La función de fitness](#la-función-de-fitness)
- [Comunicación entre el supervisor y los robots](#comunicación-entre-el-supervisor-y-los-robots)
- [Una corrida de ejemplo](#una-corrida-de-ejemplo)
- [Requisitos](#requisitos)
- [Uso](#uso)
- [Parámetros](#parámetros)
- [Resultados de una corrida](#resultados-de-una-corrida)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Pruebas](#pruebas)
- [Limitaciones](#limitaciones)
- [Referencia](#referencia)

## Contexto: swarm-bots y agregación

Un **swarm-bot** es un robot formado por un enjambre de robots pequeños, los
**s-bots**, que pueden conectarse y desconectarse entre sí. Cada s-bot es simple:
pocos sensores, dos ruedas y poca capacidad de cómputo. Unidos, pueden resolver
tareas que ninguno resuelve solo, como formar cadenas de tracción para mover
objetos pesados o cruzar terreno irregular.

Antes de conectarse, los s-bots tienen que encontrarse. Esa tarea es la
**agregación**: que robots dispersos se reúnan en un grupo usando solo lo que
cada uno percibe a su alrededor, sin un mapa ni un líder.

Diseñar a mano las reglas que producen ese comportamiento colectivo es difícil,
porque el resultado global surge de muchas interacciones locales. La **evolución
artificial** evita ese problema: se define *qué* se quiere (una función de fitness)
y un algoritmo genético busca *cómo* lograrlo.

Este proyecto sigue la idea del artículo con algunas adaptaciones:

| | Artículo (Dorigo et al., 2004) | Este proyecto |
|---|---|---|
| Robot | s-bot | e-puck en Webots; no se conectan físicamente |
| Cómo se perciben los robots | sensores del s-bot | LED rojo de cada e-puck, detectado con los sensores de luz de los demás |
| Distancia a la que un robot deja de contar | $R(n) = r(n) + k$ | $R(n) = 2\,r(n)$ |
| Fitness | suma de $D(t)\cdot S(t)$ en cada ciclo | promedio en muestras cada 5 s, normalizado entre 0 y 1 |

## Cómo funciona

<p align="center">
  <img src="docs/images/arena_vista_superior.jpg" alt="Vista superior de la arena de 1.5 × 1.5 m con los seis e-puck agrupados" width="420">
</p>

1. **La arena** mide 1.5 × 1.5 m y está rodeada de paredes. La única luz de la
   escena es la de los LED de los robots.
2. **Seis e-puck** usan exactamente la misma red neuronal (enjambre homogéneo). En
   cada paso de 32 ms leen sus sensores, calculan con la red la velocidad de sus
   ruedas y se mueven.
3. **Un supervisor** (un robot invisible con acceso a todo el mundo) dirige la
   evolución: le envía a los robots los pesos de un individuo, los coloca al azar,
   simula 90 s, mide qué tan bien se agruparon y repite con el siguiente individuo.
4. Cuando termina de evaluar a toda la población, **el algoritmo genético** crea
   la siguiente generación a partir de los mejores, y el ciclo se repite.

## Los e-puck

<p align="center">
  <img src="docs/images/epuck_sensores.png" alt="Vista superior de un e-puck con sus 8 pares de sensores alrededor del cuerpo y sus dos ruedas" width="380">
</p>

El e-puck es un robot circular de 7.4 cm de diámetro con dos ruedas motorizadas.
Cada robot del proyecto usa:

| Dispositivo | Nombre en Webots | Qué hace |
|---|---|---|
| 8 sensores de proximidad infrarrojos | `ps0` … `ps7` | Detectan obstáculos y otros robots a menos de ~7 cm. Dan 4095 al tocar un objeto y valores cercanos a 0 cuando no hay nada. |
| 8 sensores de luz | `ls0` … `ls7` | Miden la luz que llega desde cada dirección. Dan 4095 en la oscuridad y bajan hasta 0 con luz intensa. |
| LED del cuerpo | `led8` | Cada robot lo enciende al iniciar. Es una fuente de luz roja que **los demás detectan con sus sensores de luz**: así un robot sabe hacia dónde están sus compañeros. |
| 2 motores | `left wheel motor`, `right wheel motor` | Controlados por velocidad, de −6.28 a 6.28 rad/s. |
| Receiver y Emitter | `receiver`, `emitter` | Radio para recibir los pesos y reportar sus velocidades ([ver abajo](#comunicación-entre-el-supervisor-y-los-robots)). |

Los sensores de proximidad y de luz están en las mismas 8 posiciones, repartidas
alrededor del cuerpo y más concentradas al frente. Antes de entrar a la red, cada
lectura se **divide entre 4095** para quedar entre 0 y 1.

Los robots no conocen su posición, ni la de los demás, ni nada sobre la evolución:
solo reaccionan a lo que sienten con la red que recibieron.

## La red neuronal

<p align="center">
  <img src="docs/images/red_neuronal.png" alt="Red neuronal de 16 entradas (ps0 a ps7 y ls0 a ls7), 4 neuronas ocultas y 2 salidas (velocidad de las ruedas izquierda y derecha)" width="560">
</p>

Es una red con una capa oculta, **16 → 4 → 2**, y activación $\tanh$ en ambas capas:

$$
\mathbf{h} = \tanh(\mathbf{x}\,W_1 + \mathbf{b}_1), \qquad
\mathbf{y} = \tanh(\mathbf{h}\,W_2 + \mathbf{b}_2)
$$

- $\mathbf{x}$: las 16 lecturas normalizadas (primero `ps0`…`ps7`, después `ls0`…`ls7`).
- $\mathbf{y}$: dos valores en $(-1, 1)$ que se multiplican por 6.28 rad/s para
  obtener la velocidad de la rueda izquierda y de la derecha.

Tiene **78 parámetros**:

| Parte | Cantidad |
|---|---|
| Pesos entrada → oculta ($W_1$, 16 × 4) | 64 |
| Sesgos de la capa oculta ($\mathbf{b}_1$) | 4 |
| Pesos oculta → salida ($W_2$, 4 × 2) | 8 |
| Sesgos de salida ($\mathbf{b}_2$) | 2 |
| **Total** | **78** |

## El genoma

Cada individuo es una cadena de bits que codifica los 78 parámetros, en el orden
de la tabla anterior. Cada parámetro usa **6 bits** (el primero es el más
significativo), así que el genoma mide 78 × 6 = **468 bits**.

Un grupo de 6 bits es un entero $k$ entre 0 y 63, que se convierte en un peso en
el intervalo **[−3, 3]**:

$$
w = -3 + 6 \cdot \frac{k}{63}
$$

| Bits | $k$ | Peso |
|---|---|---|
| `000000` | 0 | −3.000 |
| `011111` | 31 | −0.048 |
| `100000` | 32 | 0.048 |
| `111111` | 63 | 3.000 |

Hay 64 valores posibles separados por ≈ 0.095. Como los dos extremos están
incluidos, el 0 no se puede representar exactamente; los valores más cercanos son
±0.048.

La decodificación se hace en el supervisor: los robots reciben los pesos ya
convertidos y nunca ven bits.

## El algoritmo genético

```mermaid
flowchart TD
    A[Población inicial: 20 genomas aleatorios] --> B[Evaluar cada individuo en la simulación]
    B --> C[Guardar fitness, resumen y mejor individuo]
    C --> D{¿Última generación?}
    D -- sí --> E[Fin: la simulación se pone en pausa]
    D -- no --> F[Crear 20 hijos: selección, cruce y mutación]
    F --> G[Guardar la nueva población]
    G --> B
```

1. **Población inicial.** 20 genomas con bits al azar (`POPULATION_SIZE`).
2. **Evaluación.** Cada individuo se evalúa en un episodio de 90 s (o en
   `TRIALS_PER_INDIVIDUAL` episodios promediados). Los seis robots usan sus pesos y
   empiezan en posiciones y orientaciones aleatorias.
3. **Selección de padres** (`SELECTION_METHOD`):
   - **Torneo** (por defecto): se toman 5 individuos distintos al azar
     (`TOURNAMENT_SIZE`) y los dos con mayor fitness son los padres.
   - **Ruleta**: la probabilidad de cada individuo es proporcional a su fitness
     menos el fitness mínimo de la población, así que importa qué tan lejos está
     de los demás y no la escala del fitness. El peor individuo nunca se elige. Si
     todos tienen el mismo fitness, la elección es uniforme.
4. **Cruce** (`CROSSOVER_METHOD`): el hijo combina segmentos de los dos padres.
   - **Dos puntos** (por defecto): se eligen dos cortes; el hijo toma el inicio y
     el final del primer padre, y el tramo de en medio del segundo.
   - **Un punto**: un solo corte; el hijo toma el inicio del primer padre y el
     resto del segundo.
5. **Mutación.** Cada bit del hijo se invierte con probabilidad 1/468
   (`MUTATION_RATE`), es decir, en promedio un bit por hijo.
6. **Reemplazo.** Los 20 hijos forman la generación siguiente. **No hay
   elitismo**: ningún individuo pasa sin cambios, así que el mejor de una
   generación puede perderse en la siguiente. El mejor individuo de toda la corrida
   siempre queda guardado en `best.json`.

Todo lo aleatorio sale de una sola semilla. Cada generación usa un generador
derivado de la semilla y del número de generación, así que **una corrida
interrumpida y continuada produce lo mismo** que si no se hubiera detenido.

## La función de fitness

El fitness mide dos cosas a la vez: que los robots estén **juntos** y que se
muevan **sin girar sobre sí mismos**. Se calcula en $T = 18$ muestras, una cada
5 s de los 90 s del episodio, con $n = 6$ robots.

### Calidad de agregación $D(t)$

Para cada robot $i$ se calcula su distancia al centroide del grupo:

$$
d_i(t) = \left\lVert \mathbf{X}_i(t) - \frac{1}{n}\sum_{j=1}^{n} \mathbf{X}_j(t) \right\rVert
$$

donde $\mathbf{X}_i(t)$ es la posición $(x, y)$ del robot $i$. Esa distancia se
convierte en un aporte entre 0 y 1:

$$
D_i(t) =
\begin{cases}
1 & \text{si } d_i(t) < r(n) \\[4pt]
\dfrac{2\,r(n) - d_i(t)}{r(n)} & \text{si } r(n) \le d_i(t) < 2\,r(n) \\[4pt]
0 & \text{si } d_i(t) \ge 2\,r(n)
\end{cases}
\qquad\text{con}\qquad
r(n) = \frac{r_s}{\sin(\pi / n)}
$$

$r(n)$ es el radio del círculo en el que caben $n$ robots de radio $r_s$ uno junto
a otro. Con $r_s = 0.08$ m (`ROBOT_RADIUS`) y 6 robots, $r(6) = 16$ cm: un robot a
menos de 16 cm del centroide cuenta completo, y uno a más de 32 cm no cuenta.

<p align="center">
  <img src="docs/images/agregacion.png" alt="Aporte de un robot según su distancia al centroide: 1 hasta 16 cm, baja en línea recta hasta 0 a los 32 cm" width="640">
</p>

La calidad de agregación es la suma de los aportes, de 0 a $n$:

$$
D(t) = \sum_{i=1}^{n} D_i(t)
$$

### Calidad de movimiento $S(t)$

Compara la velocidad de la rueda izquierda $sl_i$ y la de la derecha $sr_i$ de
cada robot:

$$
S(t) = \frac{1}{n}\sum_{i=1}^{n}\left(1 - \frac{\lvert sl_i(t) - sr_i(t)\rvert}{2\,s_m}\right)
$$

con $s_m = 6.28$ rad/s (`MAX_SPEED`). Vale 1 si las dos ruedas giran igual
(avanzar recto o estar quieto) y 0 si giran en sentidos opuestos a velocidad
máxima (girar en el lugar). Sin este término, la evolución tiende a encontrar
robots que giran en círculos, una forma fácil de moverse sin alejarse.

### Fitness final

$$
F = \frac{1}{n\,T}\sum_{t=1}^{T} D(t)\cdot S(t)
$$

Dividir entre $n$ lo normaliza: **el fitness va de 0 a 1**, sin importar cuántos
robots haya.

- **1** significaría que en todas las muestras los seis robots están a menos de
  16 cm del centroide y ninguno gira. En la práctica no se alcanza, porque al
  principio los robots están dispersos y para juntarse necesitan girar.
- **0** significa que nunca hubo robots cerca del centroide o que todos giraron
  en el lugar.

Como las posiciones iniciales son aleatorias, el mismo individuo puede obtener
fitness distintos en episodios distintos. `TRIALS_PER_INDIVIDUAL` permite
promediar varios episodios para reducir ese ruido.

## Comunicación entre el supervisor y los robots

El supervisor y los robots son programas separados. Se comunican con los
dispositivos **Emitter** y **Receiver** de Webots, que simulan radios: un Emitter
envía mensajes por un canal numerado y todos los Receiver de ese canal los reciben
en el siguiente paso de simulación.

| Canal | Dirección | Mensaje (JSON) |
|---|---|---|
| 1 (`WEIGHTS_CHANNEL`) | supervisor → los 6 robots | `{"type": "weights", "episode": 12, "weights": [78 números]}` |
| 2 (`VELOCITY_CHANNEL`) | cada robot → supervisor | `{"type": "velocity", "robot": "e-puck(3)", "episode": 12, "left": 4.1, "right": 3.9}` |

- Un solo mensaje de pesos llega a los seis robots, porque todos comparten la
  misma red.
- Cada robot reporta sus velocidades en cada paso; el supervisor las usa para
  calcular $S(t)$. Las posiciones no se reportan: el supervisor las lee
  directamente del mundo.
- **El número de episodio** evita mezclar individuos. Los mensajes tardan un paso
  en llegar, así que justo después de cambiar de individuo los robots todavía
  reportan velocidades de la red anterior. Esos reportes llevan el episodio viejo
  y el supervisor los descarta.

## Una corrida de ejemplo

Las gráficas de esta sección salen de una corrida real de 20 generaciones con los
parámetros por defecto (un episodio por individuo) y la semilla 2026, ejecutada en
Webots sin interfaz gráfica.

### Fitness por generación

Esta es la gráfica que genera `scripts/plot_fitness.py`:

<p align="center">
  <img src="docs/images/fitness_ejemplo.png" alt="Fitness por generación en 20 generaciones: el promedio sube de 0.11 a 0.70 y el mejor de 0.61 a 0.80" width="760">
</p>

- **Promedio (naranja):** sube de 0.11 a 0.70. Es la señal más clara de que la
  evolución funciona: cada vez más individuos logran juntar a los robots.
- **Mejor (azul):** sube más despacio, de 0.61 a 0.80, y a veces baja. Sin
  elitismo el mejor individuo no se conserva, y con un solo episodio por individuo
  parte de su fitness depende de la suerte en las posiciones iniciales.
- **Franja (del peor al mejor):** durante casi toda la corrida el peor individuo
  tiene un fitness cercano a 0, porque la mutación y el cruce siguen produciendo
  algunas redes malas. En la generación 20 el peor ya tiene 0.57: la población
  converge a un comportamiento parecido.

### Un episodio

Para ver cómo se mueven los robots, se simuló 10 veces el mejor individuo de la
corrida (generación 20, fitness 0.80), cada vez desde posiciones iniciales
distintas, y se registró la posición de cada robot en cada paso. En 9 de los 10
episodios obtuvo entre 0.56 y 0.83 (mediana 0.70). Este es uno típico:

<p align="center">
  <img src="docs/images/trayectorias.png" alt="Izquierda: los seis robots parten de las esquinas y los lados de la arena y se reúnen en el centro. Derecha: la distancia de cada robot al centroide baja de unos 70 cm a menos de 10 cm en 40 s y se mantiene así" width="900">
</p>

- **Izquierda:** la arena vista desde arriba. Los círculos vacíos son las
  posiciones iniciales y los llenos, las finales. Los robots avanzan casi en línea
  recta hacia los demás, guiados por la luz de sus LED.
- **Derecha:** la distancia de cada robot al centroide del grupo. En unos 13 s el
  promedio baja a menos de 32 cm (donde un robot empieza a sumar en $D(t)$), y hacia los
  40 s todos están a menos de 16 cm. Desde ahí el grupo se queda quieto y junto: así
  $D(t)$ y $S(t)$ quedan cerca de su máximo el resto del episodio.

El fitness no llega a 1 porque los primeros 40 s, mientras los robots se acercan,
cuentan en el promedio.

En uno de los 10 episodios, el mismo individuo obtuvo 0:

<p align="center">
  <img src="docs/images/trayectorias_fallo.png" alt="Izquierda: tres robots que empiezan a la izquierda se juntan contra la pared inferior y tres que empiezan a la derecha, contra la pared superior. Derecha: todos quedan a más de 60 cm del centroide durante todo el episodio" width="900">
</p>

Tres robots empezaron a la izquierda y tres a la derecha. Cada trío se encontró y
formó su propio grupo contra una pared, pero los dos grupos nunca se vieron entre
sí. Como el centroide quedó en medio, todos los robots están lejos de él y $D(t)$
vale 0. Es un fallo típico de la agregación: **varios grupos pequeños en lugar de
uno**.

## Requisitos

- [Webots](https://cyberbotics.com/) (el mundo se creó con R2025a).
- Python 3.9 o superior: el mismo que use Webots (*Tools → Preferences → Python command*).
- Dependencias (numpy y matplotlib):

  ```
  pip install -r requirements.txt
  ```

## Uso

### Evolucionar

1. Revisa los parámetros en [`swarm/config.py`](swarm/config.py). `MODE` debe ser
   `"evolve"` y `RESUME_RUN`, `None`.
2. Abre `worlds/Aggregation.wbt` en Webots e inicia la simulación. El modo rápido
   (*Fast*, ⏩) acelera mucho la evolución.
3. La consola de Webots muestra el fitness de cada individuo y el resumen de cada
   generación. Los resultados se guardan en `results/<fecha-hora>/`.
4. Al terminar todas las generaciones, la simulación se pone en pausa.

### Continuar una corrida interrumpida

Pon en `RESUME_RUN` el nombre de su carpeta (por ejemplo `"20261214-153000"`) y
vuelve a iniciar la simulación. Continúa desde la última población guardada; si
una generación quedó a medias, la repite desde el principio. Los parámetros del
genoma y el tamaño de la población deben ser los mismos de la corrida original.

Cuando quieras empezar una corrida nueva, regresa `RESUME_RUN` a `None`.

### Ver el mejor individuo

Cambia `MODE` a `"replay"` e inicia la simulación. Se carga el mejor individuo de
la corrida más reciente (o de `REPLAY_RUN`) y se simula episodio tras episodio,
cada vez desde posiciones aleatorias distintas, mostrando su fitness en la consola.

### Graficar el fitness

Desde la raíz del proyecto:

```
python scripts/plot_fitness.py                     # corrida más reciente
python scripts/plot_fitness.py 20261214-153000     # corrida indicada
python scripts/plot_fitness.py --show              # además abre una ventana
python scripts/plot_fitness.py --output grafica.png
```

Guarda `fitness.png` en la carpeta de la corrida. La gráfica lee `summary.csv`,
que se escribe al terminar cada generación, así que necesita al menos una
generación completa.

## Parámetros

Todos los parámetros están en [`swarm/config.py`](swarm/config.py). Los marcados
como *derivados* se calculan a partir de otros y no se editan.

### Modo y resultados

| Parámetro | Valor | Descripción |
|---|---|---|
| `MODE` | `"evolve"` | `"evolve"` evoluciona una población; `"replay"` reproduce el mejor individuo de una corrida. |
| `RESULTS_DIR` | `results/` | Carpeta donde se crea una subcarpeta por corrida. |
| `RUN_NAME` | `None` | Sufijo opcional para el nombre de la carpeta de una corrida nueva; por ejemplo, `"torneo_k3"` da `20261214-153000_torneo_k3`. |
| `RESUME_RUN` | `None` | Carpeta de una corrida para continuarla. `None` crea una corrida nueva. |
| `SEED` | `None` | Semilla de una corrida nueva. `None` elige una al azar. Siempre se guarda en `config.json`, así que cualquier corrida se puede repetir. |
| `REPLAY_RUN` | `None` | Corrida cuyo mejor individuo se reproduce en modo `"replay"`. `None` usa la más reciente. |
| `REPLAY_EPISODES` | `None` | Episodios a reproducir. `None` reproduce sin fin. |

### Algoritmo genético

| Parámetro | Valor | Descripción |
|---|---|---|
| `POPULATION_SIZE` | 20 | Individuos por generación. |
| `GENERATIONS` | 50 | Generaciones que se evalúan en una corrida. |
| `SELECTION_METHOD` | `"tournament"` | `"tournament"` (torneo) o `"roulette"` (ruleta). |
| `TOURNAMENT_SIZE` | 5 | Individuos que compiten en cada torneo. Un torneo más grande favorece más a los mejores. |
| `CROSSOVER_METHOD` | `"two_point"` | `"two_point"` (dos puntos) o `"one_point"` (un punto). |
| `TRIALS_PER_INDIVIDUAL` | 1 | Episodios que se promedian para obtener el fitness de un individuo. Más episodios dan un fitness menos ruidoso, pero tardan más. |
| `MUTATION_RATE` | 1/468 | *Derivado* (`1 / GENOME_LENGTH`). Probabilidad de invertir cada bit. |

### Robots y sensores

| Parámetro | Valor | Descripción |
|---|---|---|
| `ROBOT_DEFS` | `SBOT1` … `SBOT6` | Nombres DEF de los robots en el mundo; el supervisor los usa para encontrarlos. |
| `MAX_SPEED` | 6.28 | Velocidad máxima de las ruedas (rad/s). Escala las salidas de la red y se usa en $S(t)$. |
| `LEFT_MOTOR_NAME`, `RIGHT_MOTOR_NAME` | `"left wheel motor"`, `"right wheel motor"` | Nombres de los motores en Webots. |
| `DISTANCE_SENSOR_NAMES` | `ps0` … `ps7` | Sensores de proximidad, en el orden en que entran a la red. |
| `LIGHT_SENSOR_NAMES` | `ls0` … `ls7` | Sensores de luz; entran a la red después de los de proximidad. |
| `DISTANCE_SENSOR_MAX` | 4095 | Valor máximo de los sensores de proximidad; se usa para normalizar. |
| `LIGHT_SENSOR_MAX` | 4095 | Valor máximo de los sensores de luz; se usa para normalizar. |
| `LED_NAME` | `"led8"` | LED que cada robot enciende para que los demás lo detecten. |
| `ROBOT_RADIUS` | 0.08 | Radio $r_s$ (m) con el que se calcula la distancia de agregación $r(n)$. |

### Comunicación

| Parámetro | Valor | Descripción |
|---|---|---|
| `EMITTER_NAME`, `RECEIVER_NAME` | `"emitter"`, `"receiver"` | Nombres de los dispositivos de radio en los robots y en el supervisor. |
| `WEIGHTS_CHANNEL` | 1 | Canal de los pesos (supervisor → robots). |
| `VELOCITY_CHANNEL` | 2 | Canal de las velocidades (robots → supervisor). |

Los canales también están escritos en los nodos de `worlds/Aggregation.wbt`. Si
cambias uno aquí, cámbialo también en el mundo.

### Red neuronal y genoma

| Parámetro | Valor | Descripción |
|---|---|---|
| `INPUT_SIZE` | 16 | *Derivado*: sensores de proximidad más sensores de luz. |
| `HIDDEN_SIZE` | 4 | Neuronas de la capa oculta. |
| `OUTPUT_SIZE` | 2 | Salidas: velocidad de la rueda izquierda y de la derecha. |
| `WEIGHT_COUNT` | 78 | *Derivado*: pesos y sesgos de la red. |
| `BITS_PER_WEIGHT` | 6 | Bits por peso (64 valores posibles). |
| `WEIGHT_MIN`, `WEIGHT_MAX` | −3, 3 | Intervalo de los pesos. |
| `GENOME_LENGTH` | 468 | *Derivado* (`WEIGHT_COUNT × BITS_PER_WEIGHT`): bits del genoma. |

### Episodios

| Parámetro | Valor | Descripción |
|---|---|---|
| `EPISODE_DURATION_MS` | 90 000 | Duración de un episodio en tiempo simulado (ms). |
| `SAMPLE_INTERVAL_MS` | 5 000 | Cada cuánto se toman posiciones y velocidades para el fitness (ms). |
| `START_POSITIONS` | cuadrícula 4 × 4 | Posiciones iniciales posibles, con $x, y \in \{-0.6, -0.2, 0.2, 0.6\}$ m. Cada robot recibe una celda distinta al azar y una orientación aleatoria. |

## Resultados de una corrida

```
results/20261214-153000/
├── config.json          # semilla, fecha y todos los parámetros usados
├── populations/
│   ├── generation_000.csv   # población inicial: un genoma (468 bits) por fila
│   └── ...
├── fitness.csv          # generation, individual, fitness: cada individuo evaluado
├── summary.csv          # generation, best, mean, worst, std: una fila por generación
├── best.json            # mejor individuo de la corrida: genoma, pesos, fitness y de dónde salió
└── fitness.png          # gráfica (la crea scripts/plot_fitness.py)
```

Las generaciones se numeran desde 0 en los archivos; la gráfica y la consola las
muestran desde 1.

## Estructura del proyecto

```
controllers/
├── sbot_controller/        # controlador de los 6 robots: sensores → red → ruedas
└── supervisor_controller/  # evolución y reproducción
swarm/                      # código compartido; no depende de Webots
├── config.py               # todos los parámetros
├── genome.py               # genomas aleatorios y decodificación bits → pesos
├── neural_network.py       # red 16-4-2
├── genetic_algorithm.py    # selección, cruce y mutación
├── fitness.py              # D(t), S(t) y fitness
├── messages.py             # mensajes de radio entre supervisor y robots
└── storage.py              # carpetas de resultados
scripts/plot_fitness.py     # gráfica de fitness por generación
tests/                      # pruebas con pytest
worlds/Aggregation.wbt      # arena, 6 e-puck y supervisor
docs/images/                # imágenes de este README
```

## Pruebas

```
pip install -r requirements-dev.txt
python -m pytest
```

Las pruebas no necesitan Webots. Los controladores se prueban con un sustituto
del módulo `controller` de Webots (`tests/fake_controller.py`), así que validan
el protocolo de mensajes, el guardado de resultados y los modos de ejecución,
pero no el comportamiento físico de los robots.

## Limitaciones

- **Alcance de la luz.** La intensidad del LED disminuye con el cuadrado de la
  distancia. Si un robot empieza muy lejos de los demás, sus sensores de luz casi
  no los perciben y tiene que encontrarlos explorando.
- **Robots rígidos.** Los e-puck no se conectan entre sí. Una vez agrupados no
  pueden moverse como un solo cuerpo; lo mejor que pueden hacer es mantenerse
  juntos.
- **Fitness ruidoso.** Con un solo episodio por individuo, la suerte en las
  posiciones iniciales influye en el fitness: un individuo puede guardarse como
  el mejor por un episodio afortunado. Subir `TRIALS_PER_INDIVIDUAL` reduce ese
  efecto a cambio de más tiempo.
- **Varios grupos.** Si los robots empiezan separados en dos zonas, pueden formar
  dos grupos que no se ven entre sí ([ejemplo](#un-episodio)).
- **Tiempo de simulación.** Sin interfaz gráfica, un episodio de 90 s tardó
  entre 12 y 20 s en la corrida de ejemplo, así que una generación de 20
  individuos tarda de 4 a 7 minutos y una corrida de 50 generaciones, de 4 a 6
  horas.
- **Sin elitismo.** El mejor individuo de una generación puede perderse, así que
  el mejor fitness por generación no siempre sube.

## Referencia

Dorigo, M., Trianni, V., Şahin, E., Groß, R., Labella, T. H., Baldassarre, G.,
… & Gambardella, L. M. (2004). Evolving self-organizing behaviors for a
swarm-bot. *Autonomous Robots*, 17(2), 223–245.
