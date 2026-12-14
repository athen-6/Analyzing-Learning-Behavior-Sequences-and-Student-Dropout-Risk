import matplotlib.pyplot as plt
import seaborn as sns

from .paths import FIGURES

RESULT_COLORS = {
    "Withdrawn": "#C34928",
    "Fail": "#AA6A00",
    "Pass": "#00796B",
    "Distinction": "#365DA8",
}


def set_style():
    sns.set_theme(
        style="whitegrid",
        font="DejaVu Sans",
        palette=["#365DA8", "#C34928", "#00796B", "#80559D", "#AA6A00"],
        rc={
            "figure.figsize": (9, 5),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "grid.alpha": 0.3,
            "savefig.dpi": 300,
        },
    )


def save_figure(fig: plt.Figure, section: str, name: str):
    folder = FIGURES / section
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    return path
