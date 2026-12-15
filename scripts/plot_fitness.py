"""Grafica la evolución del fitness de una corrida.

Uso (desde la raíz del proyecto)::

    python scripts/plot_fitness.py                 # corrida más reciente
    python scripts/plot_fitness.py 20261214-153000 # corrida indicada
    python scripts/plot_fitness.py --show          # además abre una ventana

La imagen se guarda como ``fitness.png`` dentro de la carpeta de la corrida, salvo
que se indique otra ruta con ``--output``.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

from swarm import config  # noqa: E402
from swarm.storage import RunStorage  # noqa: E402

BEST_COLOR = "#257de0"
MEAN_COLOR = "#f47230"
RANGE_COLOR = "#cce3fd"
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"


def parse_args(argv=None):
    """Lee los argumentos de la línea de comandos.

    Args:
        argv (list[str] | None): Argumentos; ``None`` usa ``sys.argv``.

    Returns:
        argparse.Namespace: Argumentos ``run``, ``output`` y ``show``.
    """
    parser = argparse.ArgumentParser(description="Grafica el fitness por generación de una corrida.")
    parser.add_argument(
        "run",
        nargs="?",
        help="Nombre de la carpeta de la corrida en results/ (por defecto, la más reciente).",
    )
    parser.add_argument("--output", type=Path, help="Ruta de la imagen (por defecto, <corrida>/fitness.png).")
    parser.add_argument("--show", action="store_true", help="Abrir también una ventana con la gráfica.")
    return parser.parse_args(argv)


def plot_summary(summary, title):
    """Crea la figura de mejor, promedio y rango de fitness por generación.

    Args:
        summary (dict[str, numpy.ndarray]): Columnas de ``summary.csv``.
        title (str): Título de la figura.

    Returns:
        matplotlib.figure.Figure: La figura creada.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    generations = summary["generation"] + 1  # se muestran como 1, 2, 3…

    figure, axes = plt.subplots(figsize=(9, 5), dpi=150)
    axes.fill_between(
        generations, summary["worst"], summary["best"],
        color=RANGE_COLOR, linewidth=0, label="Rango (peor a mejor)",
    )
    axes.plot(generations, summary["best"], color=BEST_COLOR, linewidth=2, label="Mejor")
    axes.plot(generations, summary["mean"], color=MEAN_COLOR, linewidth=2, label="Promedio")

    # Etiquetas directas al final de cada línea.
    for key, label, color in (("best", "Mejor", BEST_COLOR), ("mean", "Promedio", MEAN_COLOR)):
        axes.plot(generations[-1], summary[key][-1], marker="o", markersize=5, color=color)
        axes.annotate(
            f"{label} {summary[key][-1]:.2f}",
            xy=(generations[-1], summary[key][-1]),
            xytext=(8, 0), textcoords="offset points",
            va="center", fontsize=9, color=TEXT_COLOR,
        )

    axes.set_title(title, loc="left", fontsize=12, color=TEXT_COLOR)
    axes.set_xlabel("Generación", color=SECONDARY_TEXT_COLOR)
    axes.set_ylabel("Fitness", color=SECONDARY_TEXT_COLOR)
    axes.set_ylim(bottom=0)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))  # las generaciones son enteras
    axes.margins(x=0.02)
    axes.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(SECONDARY_TEXT_COLOR)
    axes.tick_params(colors=SECONDARY_TEXT_COLOR)
    # La leyenda va debajo del área de datos: encima de la franja, su muestra se confundiría con ella.
    axes.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, labelcolor=TEXT_COLOR,
    )

    figure.tight_layout()
    return figure


def main(argv=None):
    """Punto de entrada del script.

    Args:
        argv (list[str] | None): Argumentos; ``None`` usa ``sys.argv``.

    Returns:
        pathlib.Path: Ruta de la imagen guardada.
    """
    args = parse_args(argv)
    if not args.show:
        matplotlib.use("Agg")

    path = config.RESULTS_DIR / args.run if args.run else RunStorage.latest_run(config.RESULTS_DIR)
    storage = RunStorage.open(path)
    figure = plot_summary(storage.read_summary(), f"Fitness por generación · {storage.path.name}")

    output = args.output or storage.path / "fitness.png"
    figure.savefig(output, bbox_inches="tight", pad_inches=0.15)
    print(f"Gráfica guardada en {output}")

    if args.show:
        import matplotlib.pyplot as plt

        plt.show()
    return output


if __name__ == "__main__":
    main()
