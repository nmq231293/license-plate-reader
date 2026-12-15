"""Shared matplotlib style for the report figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894"]  # colour-blind safe, always used in this order

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b5b5b5",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": "#e8e8e8",
        "text.color": "#191919",
        "axes.labelcolor": "#666666",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "legend.frameon": False,
    }
)
