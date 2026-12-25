import random
from pathlib import Path

import torch
import torch.nn.functional as F

from viz import plot_embeddings_2d, plot_loss_curve, plot_lr_sweep
def build_dataset(words, block_size, stoi):
    X = []
    Y = []

    for w in words:
        context = [0] * block_size
        w = list(w) + ["."]
        for c in w:
            ix = stoi[c]

            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]

    X = torch.tensor(X)
    Y = torch.tensor(Y)

    return X, Y


def run_lr_sweep(forward, parameters, Xtr, Ytr, batch_size, steps=1000):
    lre = torch.linspace(-3, 0, steps)
    lrs = 10 ** lre
    sweep_losses = []
    for i in range(steps):
        batch = torch.randint(0, len(Xtr), (batch_size,))
        _, loss = forward(Xtr[batch], Ytr[batch])
        for p in parameters:
            p.grad = None
        loss.backward()
        lr = lrs[i]
        for p in parameters:
            p.data += -lr * p.grad
        sweep_losses.append(loss.item())
    out_path = plot_lr_sweep(lre, sweep_losses)
    print(f"Saved LR sweep plot to {out_path}")

if __name__ == "__main__":
    words = (Path(__file__).parent / "names.txt").read_text().splitlines()

    vocab = ["."] + sorted(set(c for w in words for c in w))
    vocab_size = len(vocab)

    stoi = {c: i for i, c in enumerate(vocab)}
    itos = {i: c for c, i in stoi.items()}
    print(f"Loaded {len(words)} names, vocab size {len(vocab)}")

    # TODO 1: Build context-window dataset & train / dev / test splits
    # - Pick block_size (context length, e.g. 3 characters predicting the 4th).
    # - Write build_dataset(words, block_size, stoi) returning:
    #     X -> int64 tensor of shape (N, block_size)
    #     Y -> int64 tensor of shape (N,)
    #   Start each word with context = [0] * block_size, append "." at the end,
    #   record (context, target_ix), then slide: context = context[1:] + [target_ix].
    # - Shuffle words reproducibly with random.seed(42) and random.shuffle(words).
    # - Split 80% / 10% / 10% into (Xtr, Ytr), (Xdev, Ydev), (Xte, Yte).

    block_size = 5
    random.seed(42)
    random.shuffle(words)

    split1, split2 = int(0.8 * len(words)), int(0.9 * len(words))
    Xtr, Ytr = build_dataset(words[:split1], block_size, stoi)
    Xdev, Ydev = build_dataset(words[split1:split2], block_size, stoi)
    Xte, Yte = build_dataset(words[split2:], block_size, stoi)

    # TODO 2: Initialize embedding table C and 2-layer MLP weights/biases (W1, b1, W2, b2).
    # Useful APIs: torch.randn(..., generator=g), p.requires_grad, p.nelement()
    # Outputs: parameters list [C, W1, b1, W2, b2] with gradients enabled; print total param count.

    emb_dim = 10
    g = torch.Generator().manual_seed(2147483647)

    # create embeddings table C which projects all vocab_size possible token idxs into emb_dim vector space
    C = torch.randn((vocab_size, emb_dim), generator=g, requires_grad=True)

    num_neurons = 200

    # layer 1 takes, for each input sample, the embedded vectors of each of the block_size context tokens
    # layer 1: input: (n_samples, block_size, emb_dim) -> output (n_samples, num_neurons)
    # so layer 1 should have shape (block_size * emb_dim, num_neurons).'
    # It's bias should just have shape (num_neurons), so that when it is added to the output matrix of (n_samples, num_neurons)
    #   it is broadcasted over the tows (each neurons bias is added to every row/independant sample)
    W1 = torch.randn((block_size * emb_dim, num_neurons), generator=g, requires_grad=True)
    b1 = torch.randn(num_neurons, generator=g, requires_grad=True)

    # layer 2 takes the layer 1 output (n_samples, num_neurons) and produces a vector of length vocab_size for each sample
    # representing the logits that will be made into a prob distribution over the possible predicted tokens for each sample
    # therefore it should have shape (num_neurons, vocab_size) and its bias have dim (vocab_size)
    W2 = torch.randn((num_neurons, vocab_size), generator=g, requires_grad=True)
    b2 = torch.randn(vocab_size, generator=g, requires_grad=True)

    parameters = [C, W1, b1, W2, b2]
    print(f"total_params={sum(p.nelement() for p in parameters)}")

    # TODO 3: Forward pass & cross-entropy loss (consider a helper taking X, Y -> loss).
    # Useful APIs: tensor indexing C[X], .view(...), torch.tanh(...), F.cross_entropy(logits, targets)
    # Inputs: batch of context token indices X and target indices Y -> Output: scalar loss tensor.

    def forward(X, Y=None):
        L1 = torch.tanh(C[X].view(-1, block_size * emb_dim) @ W1 + b1)
        logits = L1 @ W2 + b2

        loss = F.cross_entropy(logits, Y) if Y is not None else None
        return logits, loss


    # TODO 4: Mini-batch SGD training loop (+ optional LR sweep & LR decay).
    # Useful APIs: torch.randint(...) for batch indices, .backward(), .grad, .data,
    #              torch.linspace(...) for LR sweep, .log10().item() for plotting
    # Plot helpers: plot_lr_sweep(lre, losses), plot_loss_curve(steps, log_losses)
    batch_size = 200

    RUN_LR_SWEEP = False
    if RUN_LR_SWEEP:
        run_lr_sweep(forward, parameters, Xtr, Ytr, batch_size)
        raise SystemExit(0)

    for i in range(400000):
        batch = torch.randint(0, len(Xtr), (batch_size,))
        logits, loss = forward(Xtr[batch], Ytr[batch])

        for p in parameters:
            p.grad = None
        
        if not i % 20000:
            print(f"step={i}, loss={loss.data}")

        loss.backward()

        lr = 0.1 if i < 300000 else 0.01
        for p in parameters:
            p.data += lr * -p.grad


    # TODO 5: Evaluate full train & dev loss (target: beat 2.45 down to ~2.12–2.17 on dev).
    # Useful APIs: `with torch.no_grad():`
    # Plot helper (when emb_dim == 2): plot_embeddings_2d(C, itos)
    with torch.no_grad():
        _, dev_loss = forward(Xdev, Ydev)
        _, train_loss = forward(Xtr, Ytr)

        print(f'{dev_loss=}, {train_loss=}')
        # plot_embeddings_2d(C, itos)

    # TODO 6: Sample 10–20 names from the trained MLP.
    # Useful APIs: `with torch.no_grad():`, F.softmax(...), torch.multinomial(..., generator=g), .item()
    # Inputs: sliding context window -> Output: printed generated names.

    print("sampled names:")
    with torch.no_grad():
        for i in range(10):
            out = []
            context = [0] * block_size
            while True:
                logits, loss = forward(torch.tensor([context]), None)
                probs = F.softmax(logits[0], dim=-1)
                ix = torch.multinomial(probs, num_samples=1, replacement=True, generator=g).item()

                if ix == 0:
                    break

                out.append(itos[ix])
                context = context[1:] + [ix]

            print("".join(out))

                
