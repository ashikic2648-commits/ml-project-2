import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def save_plot(fig, graph_dir, filename):
    os.makedirs(graph_dir, exist_ok=True)
    path = os.path.join(graph_dir, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return "/static/graphs/" + filename
