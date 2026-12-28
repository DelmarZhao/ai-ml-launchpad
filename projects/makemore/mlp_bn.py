"""makemore Part 3 (Ep. 4, 0:00–1:18): Kaiming init and manual BatchNorm."""

import random
from pathlib import Path

import torch
import torch.nn.functional as F

from viz import plot_activation_diagnostics, plot_loss_curve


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


if __name__ == "__main__":
    words = (Path(__file__).parent / "names.txt").read_text().splitlines()

    vocab = ["."] + sorted(set(c for w in words for c in w))
    vocab_size = len(vocab)
    stoi = {c: i for i, c in enumerate(vocab)}
    itos = {i: c for c, i in stoi.items()}

    block_size = 3
    random.seed(42)
    random.shuffle(words)
    n1 = int(0.8 * len(words))
    n2 = int(0.9 * len(words))
    Xtr, Ytr = build_dataset(words[:n1], block_size, stoi)
    Xdev, Ydev = build_dataset(words[n1:n2], block_size, stoi)
    Xte, Yte = build_dataset(words[n2:], block_size, stoi)

    n_embd = 10
    n_hidden = 200
    g = torch.Generator().manual_seed(2147483647)

    C = torch.randn((vocab_size, n_embd), generator=g)
    # Kaiming init for tanh; b1 dropped since BatchNorm cancels it
    W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5 / 3) / ((n_embd * block_size) ** 0.5)
    # shrink logits for ~uniform step-0 loss
    W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.01  
    b2 = torch.zeros(vocab_size)
    bngain = torch.ones((1, n_hidden))
    bnbias = torch.zeros((1, n_hidden))

    # Running buffers (not trained via backprop)
    bnmean_running = torch.zeros((1, n_hidden))
    bnstd_running = torch.ones((1, n_hidden))

    parameters = [C, W1, W2, b2, bngain, bnbias]
    for p in parameters:
        p.requires_grad = True
    print(f"total_params={sum(p.nelement() for p in parameters)}")

    max_steps = 200_000
    batch_size = 32
    lossi = []

    for i in range(max_steps):
        ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
        Xb, Yb = Xtr[ix], Ytr[ix]

        emb = C[Xb]
        embcat = emb.view(emb.shape[0], -1)
        hpreact = embcat @ W1

        bnmeani = hpreact.mean(0, keepdim=True)
        bnstdi = hpreact.std(0, keepdim=True)
        # do batch normalization
        hpreact = bngain * (hpreact - bnmeani) / (bnstdi + 1e-5) + bnbias
        with torch.no_grad():
            bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
            bnstd_running = 0.999 * bnstd_running + 0.001 * bnstdi

        h = torch.tanh(hpreact)
        logits = h @ W2 + b2
        loss = F.cross_entropy(logits, Yb)

        if i == 0:
            expected = -torch.tensor(1 / vocab_size).log().item()
            print(f"step 0 loss={loss.item():.4f} (expected uniform ~{expected:.4f})")
            print(f"Saved diagnostics to {plot_activation_diagnostics(hpreact, h)}")

        for p in parameters:
            p.grad = None
        loss.backward()

        lr = 0.1 if i < 100_000 else 0.01
        for p in parameters:
            p.data += -lr * p.grad

        if i % 20_000 == 0:
            print(f"{i:7d}/{max_steps:7d}: {loss.item():.4f}")
        lossi.append(loss.log10().item())

    loss_path = plot_loss_curve(
        range(len(lossi)),
        lossi,
        output_path=Path(__file__).parent / "mlp_bn_loss.png",
    )
    print(f"Saved loss curve to {loss_path}")

    with torch.no_grad():
        emb = C[Xtr]
        hpreact = emb.view(emb.shape[0], -1) @ W1
        bnmean = hpreact.mean(0, keepdim=True)
        bnstd = hpreact.std(0, keepdim=True)
        print(
            f"EMA vs exact max diff: mean={(bnmean - bnmean_running).abs().max().item():.6f}, "
            f"std={(bnstd - bnstd_running).abs().max().item():.6f}"
        )

    @torch.no_grad()
    def split_loss(split):
        x, y = {"train": (Xtr, Ytr), "val": (Xdev, Ydev), "test": (Xte, Yte)}[split]
        emb = C[x]
        hpreact = emb.view(emb.shape[0], -1) @ W1
        hpreact = bngain * (hpreact - bnmean_running) / (bnstd_running + 1e-5) + bnbias
        h = torch.tanh(hpreact)
        logits = h @ W2 + b2
        loss = F.cross_entropy(logits, y)
        print(f"{split}: {loss.item():.4f}")

    split_loss("train")
    split_loss("val")

    print("sampled names:")
    with torch.no_grad():
        for _ in range(10):
            out = []
            context = [0] * block_size
            while True:
                emb = C[torch.tensor([context])]
                hpreact = emb.view(1, -1) @ W1
                hpreact = bngain * (hpreact - bnmean_running) / (bnstd_running + 1e-5) + bnbias
                h = torch.tanh(hpreact)
                logits = h @ W2 + b2
                probs = F.softmax(logits, dim=1)
                ix = torch.multinomial(probs, num_samples=1, generator=g).item()
                if ix == 0:
                    break
                out.append(itos[ix])
                context = context[1:] + [ix]
            print("".join(out))
