"""Общий стиль графиков для отчёта: цвета, шрифты, форматирование чисел."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

from src.config import ROOT

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# Палитра проверена на различимость, в том числе при нарушениях цветового зрения
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CATEGORICAL = [BLUE, ORANGE, AQUA, "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SOURCE_COLOR = {"hagrid": BLUE, "own": ORANGE}
SOURCE_NAME = {"hagrid": "HaGRID", "own": "свои записи"}
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BACKGROUND_MARK = "#dddcd5"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

COMMA = FuncFormatter(lambda value, _pos: f"{value:g}".replace(".", ","))

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def fmt_int(n):
    return f"{int(n):,}".replace(",", " ")


def fmt_thousands(value, _pos=None):
    if value >= 1000:
        return f"{value / 1000:g} тыс."
    return f"{value:g}"


def pct(value, digits=1):
    return f"{value:.{digits}%}".replace(".", ",")


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print(f"  {name}")
    return name
