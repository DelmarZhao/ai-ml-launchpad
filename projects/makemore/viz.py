"""Matplotlib visualization helper for inspecting makemore bigram matrices."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_bigram_counts(N, itos, output_path=None):
    """Save a heatmap of the bigram count tensor N labeled by itos."""
    if output_path is None:
        output_path = Path(__file__).parent / "bigram_counts.png"
    output_path = Path(output_path)

    size = N.shape[0]
    plt.figure(figsize=(16, 16))
    plt.imshow(N, cmap="Blues")

    for i in range(size):
        for j in range(size):
            chstr = itos[i] + itos[j]
            plt.text(j, i, chstr, ha="center", va="bottom", color="black")
            plt.text(j, i, N[i, j].item(), ha="center", va="top", color="black")

    plt.axis("off")
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    return str(output_path)
