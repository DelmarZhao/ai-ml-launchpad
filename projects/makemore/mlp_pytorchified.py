"""makemore Part 3 (Ep. 4 Part 2, 1:18–end): PyTorch-ified 6-layer MLP + diagnostics."""

import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from layers import BatchNorm1d, Linear, Tanh
from viz import plot_layer_diagnostics, plot_loss_curve


def build_dataset(words, block_size, stoi):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    return torch.tensor(X), torch.tensor(Y)


def load_splits(block_size=3):
    words = (Path(__file__).parent / "names.txt").read_text().splitlines()
    vocab = ["."] + sorted(set(c for w in words for c in w))
    stoi = {c: i for i, c in enumerate(vocab)}
    itos = {i: c for c, i in stoi.items()}

    random.seed(42)
    random.shuffle(words)
    n1 = int(0.8 * len(words))
    n2 = int(0.9 * len(words))
    return (
        build_dataset(words[:n1], block_size, stoi),
        build_dataset(words[n1:n2], block_size, stoi),
        build_dataset(words[n2:], block_size, stoi),
        stoi,
        itos,
    )


def build_model(vocab_size, block_size, n_embd, n_hidden, g):
    C = torch.randn((vocab_size, n_embd), generator=g)
    layers = [
        Linear(n_embd * block_size, n_hidden, bias=False, generator=g), BatchNorm1d(n_hidden), Tanh(),
        Linear(n_hidden, n_hidden, bias=False, generator=g), BatchNorm1d(n_hidden), Tanh(),
        Linear(n_hidden, n_hidden, bias=False, generator=g), BatchNorm1d(n_hidden), Tanh(),
        Linear(n_hidden, n_hidden, bias=False, generator=g), BatchNorm1d(n_hidden), Tanh(),
        Linear(n_hidden, n_hidden, bias=False, generator=g), BatchNorm1d(n_hidden), Tanh(),
        Linear(n_hidden, vocab_size, bias=False, generator=g), BatchNorm1d(vocab_size),
    ]

    with torch.no_grad():
        layers[-1].gamma *= 0.1  # less confident initial logits
        for layer in layers[:-1]:
            if isinstance(layer, Linear):
                layer.weight *= 5 / 3

    parameters = [C] + [p for layer in layers for p in layer.parameters()]
    for p in parameters:
        p.requires_grad = True
    return C, layers, parameters


def forward(x, C, layers):
    emb = C[x]
    x = emb.view(emb.shape[0], -1)
    for layer in layers:
        x = layer(x)
    return x


def set_training(layers, mode):
    for layer in layers:
        if hasattr(layer, "training"):
            layer.training = mode


@torch.no_grad()
def eval_split(name, X, Y, C, layers):
    set_training(layers, False)
    logits = forward(X, C, layers)
    loss = F.cross_entropy(logits, Y)
    print(f"{name}: {loss.item():.4f}")
    return loss.item()


@torch.no_grad()
def sample_names(C, layers, block_size, itos, g, num_samples=10):
    set_training(layers, False)
    names = []
    for _ in range(num_samples):
        out = []
        context = [0] * block_size
        while True:
            logits = forward(torch.tensor([context]), C, layers)
            probs = F.softmax(logits, dim=1)
            ix = torch.multinomial(probs, num_samples=1, generator=g).item()
            if ix == 0:
                break
            out.append(itos[ix])
            context = context[1:] + [ix]
        names.append("".join(out))
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    block_size = 3
    n_embd = 10
    n_hidden = 100
    g = torch.Generator().manual_seed(2147483647)

    (Xtr, Ytr), (Xdev, Ydev), _, stoi, itos = load_splits(block_size)
    C, layers, parameters = build_model(len(stoi), block_size, n_embd, n_hidden, g)
    print(f"total_params={sum(p.nelement() for p in parameters)}")

    diag_steps = min(1000, args.steps)
    log_every = max(1, args.steps // 10)
    decay_step = int(0.75 * args.steps)
    lossi, ud = [], []

    for i in range(args.steps):
        ix = torch.randint(0, Xtr.shape[0], (args.batch_size,), generator=g)
        Xb, Yb = Xtr[ix], Ytr[ix]

        logits = forward(Xb, C, layers)
        loss = F.cross_entropy(logits, Yb)

        if i < diag_steps:
            for layer in layers:
                layer.out.retain_grad()

        for p in parameters:
            p.grad = None
        loss.backward()

        lr = 0.1 if i < decay_step else 0.01
        for p in parameters:
            p.data += -lr * p.grad

        if i < diag_steps:
            with torch.no_grad():
                ud.append([((lr * p.grad).std() / p.data.std()).log10().item() for p in parameters])
        if i == diag_steps - 1:
            print(f"Saved diagnostics to {plot_layer_diagnostics(layers, parameters, ud)}")

        if i % log_every == 0:
            print(f"{i:7d}/{args.steps:7d}: {loss.item():.4f}")
        lossi.append(loss.log10().item())

    loss_path = plot_loss_curve(
        range(len(lossi)),
        lossi,
        output_path=Path(__file__).parent / "mlp_pytorchified_loss.png",
    )
    print(f"Saved loss curve to {loss_path}")

    eval_split("train", Xtr, Ytr, C, layers)
    eval_split("val", Xdev, Ydev, C, layers)

    print("sampled names:")
    for name in sample_names(C, layers, block_size, itos, g, num_samples=10):
        print(name)


if __name__ == "__main__":
    main()
