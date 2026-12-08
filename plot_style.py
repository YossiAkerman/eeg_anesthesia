"""Shared figure design for the EEG analysis.

Colors, sizes, and axis styling live here so every plot uses the same
choices. Baseline, IFT, and Cut keep one color each throughout the notebook.
"""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK = "#1C2430"
MUTED = "#5E6A72"
PAPER = "#F6F3EC"
GRID = "#E4DDD0"
SPINE = "#C8C0B2"
WHITE = "#FFFFFF"

# One color per condition. Pine, clay, and ink blue stay distinct in print.
CONDITION_COLORS = {
    "Baseline": "#1E6B62",
    "IFT": "#C4622D",
    "Cut": "#2C3D6B",
}

# Epoch provenance classes: recorded, reconstructed, unusable.
QUALITY_COLORS = {
    "CLEAN": "#1E6B62",
    "RECONSTRUCTED": "#C4622D",
    "EXCLUDED": "#B9B0A2",
}
# Exploratory acceptance scenarios, from CLEAN only to the loosest threshold.
SCENARIO_COLORS = ["#1A4A45", "#4F8A80", "#8AADA4", "#E4B48A", "#C4622D"]

SIGNAL_BEFORE = "#8C8378"
SIGNAL_AFTER = "#1E6B62"
IMPUTED = "#8E3B3B"

# Gap length, from the shortest run to the longest, in one ink sequence.
GAP_CATEGORY_COLORS = {
    "Single": "#D9E4E0",
    "Short": "#7EA49B",
    "Medium": "#2F6D64",
    "Long": "#243044",
}

SIZE = {
    "signal": (10.6, 3.7),
    "pair": (11.2, 4.15),
    "gaps": (10.0, 4.5),
    "missing": (12.0, 4.5),
    "imputation": (10.4, 6.0),
    "events": (12.0, 6.0),
    "channels": (10.4, 4.7),
    "quality": (12.0, 4.6),
    "sensitivity": (15.0, 4.0),
}

LINE_WIDTH = 1.15
THIN_LINE = 0.85
BAR_WIDTH = 0.68
TITLE_SIZE = 12
LABEL_SIZE = 10
TICK_SIZE = 9
ANNOTATION_SIZE = 7
SUPTITLE_SIZE = 13


def missing_cmap():
    """Cream to deep red-brown. Dark cells are the recordings with more missing data."""
    return LinearSegmentedColormap.from_list(
        "eeg_missing",
        ["#F7F4EE", "#E4B48A", "#A24B3A", "#2C211C"],
    )


def complexity_cmap():
    """Pale paper to deep pine, for a single measure such as LZC."""
    return LinearSegmentedColormap.from_list(
        "eeg_complexity",
        ["#F6F3EC", "#8AADA4", "#1A4A45"],
    )


def text_color_for_value(value, midpoint=55):
    """Dark text on pale cells and light text on dark cells."""
    return WHITE if value >= midpoint else INK


def apply():
    """Set the font and default colors once, before a figure is drawn."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"],
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": SPINE,
        "axes.titlecolor": INK,
        "axes.labelsize": LABEL_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.frameon": False,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "axes.unicode_minus": False,
    })


def style_axis(axis, grid="y"):
    """Quiet spines and a light horizontal grid. Heatmaps pass grid=None."""
    axis.set_facecolor(PAPER)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(SPINE)
        axis.spines[side].set_linewidth(0.6)
    axis.tick_params(colors=INK, labelsize=TICK_SIZE, length=3, width=0.6)
    axis.xaxis.label.set_size(LABEL_SIZE)
    axis.yaxis.label.set_size(LABEL_SIZE)
    axis.title.set_size(TITLE_SIZE)
    if grid:
        axis.grid(axis=grid, color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
    else:
        axis.grid(False)


def finish(fig, grid="y"):
    """Apply the axis style to every panel and keep the titles inside the figure."""
    apply()
    fig.patch.set_facecolor(WHITE)
    for axis in fig.axes:
        if axis.get_label() == "<colorbar>":
            continue
        style_axis(axis, grid=grid)
    if fig._suptitle is not None:
        fig._suptitle.set_color(INK)
        fig._suptitle.set_fontsize(SUPTITLE_SIZE)
    # A colorbar axis is not compatible with tight_layout and raises a warning.
    if any(axis.get_label() == "<colorbar>" for axis in fig.axes):
        fig.subplots_adjust(top=0.86 if fig._suptitle is not None else 0.94, right=0.9)
    else:
        fig.tight_layout()
    return fig
