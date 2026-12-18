"""Plot helpers shared by every task."""
import matplotlib

matplotlib.use("Agg")   # scripts only save figures, no window needed

import matplotlib.pyplot as plt  # noqa: E402


def save_fig(path, fig=None, dpi=150):
    """Save a figure (the current one by default) and close it."""
    fig = fig or plt.gcf()
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {path}")
