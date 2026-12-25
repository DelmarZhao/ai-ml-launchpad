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


def plot_lr_sweep(lre, losses, output_path=None):
    """Save learning-rate exponent vs. loss curve for picking a good LR."""
    if output_path is None:
        output_path = Path(__file__).parent / "lr_sweep.png"
    output_path = Path(output_path)

    plt.figure(figsize=(8, 5))
    plt.plot(lre, losses)
    plt.xlabel("log10(learning rate)")
    plt.ylabel("loss")
    plt.title("Learning Rate Sweep")
    plt.grid(True, alpha=0.3)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    return str(output_path)


def plot_loss_curve(steps, log_losses, output_path=None):
    """Save training step vs. log10(loss) curve."""
    if output_path is None:
        output_path = Path(__file__).parent / "mlp_loss.png"
    output_path = Path(output_path)

    plt.figure(figsize=(8, 5))
    plt.plot(steps, log_losses)
    plt.xlabel("step")
    plt.ylabel("log10(loss)")
    plt.title("MLP Training Loss")
    plt.grid(True, alpha=0.3)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    return str(output_path)


def plot_embeddings_2d(C, itos, output_path=None):
    """Save a 2D scatter plot of character embedding table C (requires C.shape[1] == 2)."""
    if C.shape[1] != 2:
        raise ValueError(f"plot_embeddings_2d requires emb_dim == 2, got {C.shape[1]}")
    if output_path is None:
        output_path = Path(__file__).parent / "embeddings_2d.png"
    output_path = Path(output_path)

    coords = C.detach().cpu()
    plt.figure(figsize=(8, 8))
    plt.scatter(coords[:, 0].data, coords[:, 1].data, s=200)
    for i in range(coords.shape[0]):
        plt.text(
            coords[i, 0].item(),
            coords[i, 1].item(),
            itos[i],
            ha="center",
            va="center",
            color="white",
        )
    plt.grid("minor")
    plt.title("Learned 2D Character Embeddings")
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    return str(output_path)
