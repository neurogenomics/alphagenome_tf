from cycler import cycler

palette = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
    "grey": "#808080",
    "light_grey": "#D9D9D9",
}

DEFAULT_PALETTE = [
    palette["blue"],
    palette["vermillion"],
    palette["bluish_green"],
    palette["orange"],
    palette["purple"],
    palette["sky_blue"],
]

CELL_TYPE_COLOURS = {
    "HepG2": palette["blue"],
    "K562": palette["vermillion"],
}


def apply_plot_style() -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.rcParams.update({
        "axes.prop_cycle": cycler(color=DEFAULT_PALETTE),
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "axes.edgecolor": palette["black"],
        "text.color": palette["black"],
        "axes.labelcolor": palette["black"],
        "xtick.color": palette["black"],
        "ytick.color": palette["black"],
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": palette["light_grey"],
        "grid.linewidth": 0.5,
        "svg.fonttype": "none",
    })

    sns.set_theme(
        style="ticks",
        palette=DEFAULT_PALETTE,
        rc=plt.rcParams,
    )
