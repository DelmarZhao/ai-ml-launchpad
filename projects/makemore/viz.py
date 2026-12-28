"""Matplotlib visualization helpers for inspecting makemore models."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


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


def plot_activation_diagnostics(hpreact, h, output_path=None):
    """Save pre-activation histogram, tanh histogram, and saturated-neuron map."""
    if output_path is None:
        output_path = Path(__file__).parent / "bn_diagnostics.png"
    output_path = Path(output_path)

    hpreact_flat = hpreact.detach().cpu().view(-1).numpy()
    h_cpu = h.detach().cpu()
    h_flat = h_cpu.view(-1).numpy()
    saturated = h_cpu.abs() > 0.99
    sat_pct = saturated.float().mean().item() * 100.0
    dead_neurons = int(saturated.all(dim=0).sum().item())

    fig = plt.figure(figsize=(14, 8))
    gs = GridSpec(2, 2, height_ratios=[1, 1.1])

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(hpreact_flat, bins=50)
    ax1.set_title("Pre-activation (hpreact) distribution")
    ax1.set_xlabel("value")
    ax1.set_ylabel("count")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(h_flat, bins=50, range=(-1.0, 1.0))
    ax2.set_title(f"Post-activation (tanh) — {sat_pct:.1f}% saturated (|h| > 0.99)")
    ax2.set_xlabel("value")
    ax2.set_ylabel("count")
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[1, :])
    ax3.imshow(saturated.numpy(), cmap="gray", interpolation="nearest", aspect="auto")
    ax3.set_title(
        f"Saturated Activations (white: |h| > 0.99) — "
        f"{dead_neurons} dead neurons (all-white column)"
    )
    ax3.set_xlabel("hidden neuron index")
    ax3.set_ylabel("batch example index")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def plot_layer_diagnostics(layers, parameters, ud, output_path=None):
    """Save a 2x2 diagnostic figure of activations, gradients, weight grads, and update ratios."""
    import torch

    if output_path is None:
        output_path = Path(__file__).parent / "pytorchified_diagnostics.png"
    output_path = Path(output_path)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1. Tanh activation distributions
    ax = axes[0, 0]
    for i, layer in enumerate(layers[:-1]):
        if layer.__class__.__name__ == "Tanh":
            t = layer.out.detach().cpu()
            hy, hx = torch.histogram(t, density=True)
            ax.plot(
                hx[:-1].numpy(),
                hy.numpy(),
                label=(
                    f"layer {i} (mean {t.mean():+.2f}, std {t.std():.2f}, "
                    f"sat {(t.abs() > 0.97).float().mean() * 100:.1f}%)"
                ),
            )
    ax.set_title("Activation Distributions (Tanh)")
    ax.set_xlabel("activation value")
    ax.set_ylabel("density")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)

    # 2. Tanh gradient distributions
    ax = axes[0, 1]
    for i, layer in enumerate(layers[:-1]):
        if layer.__class__.__name__ == "Tanh" and layer.out.grad is not None:
            t = layer.out.grad.detach().cpu()
            hy, hx = torch.histogram(t, density=True)
            ax.plot(
                hx[:-1].numpy(),
                hy.numpy(),
                label=f"layer {i} (mean {t.mean():+.4f}, std {t.std():.4f})",
            )
    ax.set_title("Gradient Distributions (Tanh)")
    ax.set_xlabel("gradient value")
    ax.set_ylabel("density")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)

    # 3. 2D weight gradient distributions
    ax = axes[1, 0]
    for i, p in enumerate(parameters):
        if p.ndim == 2 and p.grad is not None:
            t = p.grad.detach().cpu()
            p_cpu = p.detach().cpu()
            hy, hx = torch.histogram(t, density=True)
            ax.plot(
                hx[:-1].numpy(),
                hy.numpy(),
                label=f"p{i} {tuple(p.shape)} (grad:data {t.std() / p_cpu.std():.2e})",
            )
    ax.set_title("Weight Gradient Distributions (2D)")
    ax.set_xlabel("gradient value")
    ax.set_ylabel("density")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)

    # 4. Update-to-data ratio over steps (log10)
    ax = axes[1, 1]
    for i, p in enumerate(parameters):
        if p.ndim == 2:
            ax.plot([ud[j][i] for j in range(len(ud))], label=f"p{i} {tuple(p.shape)}")
    ax.axhline(-3, color="k", linestyle="--", label="target 1e-3 (-3)")
    ax.set_title("Update-to-Data Ratio (log10)")
    ax.set_xlabel("step")
    ax.set_ylabel("log10(std(lr * grad) / std(data))")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)
