from pathlib import Path

import torch
import torch.nn.functional as F

if __name__ == "__main__":
    words = (Path(__file__).parent / "names.txt").read_text().splitlines()

    vocab = ["."] + sorted(set(c for w in words for c in w))
    stoi = {c: i for i, c in enumerate(vocab)}
    itos = {i: c for c, i in stoi.items()}
    print(f"Loaded {len(words)} names, vocab size {len(vocab)}")

    # TODO 1: Build training tensors (xs, ys)
    # - Loop over words with ["."] + list(w) + ["."] and collect input/target
    #   character index pairs into Python lists xs, ys.
    # - Convert both lists to torch.tensor(...) (lowercase `tensor` -> int64,
    #   NOT `Tensor` -> float32; F.one_hot and tensor indexing require int64).
    # - Record num = xs.nelement() (should be 228,146 bigrams).
    xs = []
    ys = []
    n = 0
    for w in words:
        w = ["."] + list(w) + ["."]
        for x, y in zip(w, w[1:]):
            xs.append(stoi[x])
            ys.append(stoi[y])
            n += 1
    
    xs = torch.tensor(xs)
    ys = torch.tensor(ys)
    

    # TODO 2: Initialize weight matrix W
    # - Create a seeded generator: torch.Generator().manual_seed(2147483647)
    # - Initialize W with shape (27, 27) via torch.randn(..., generator=g,
    #   requires_grad=True). Row i of W holds the 27 raw log-count logits for
    #   character i.
    g = torch.Generator().manual_seed(2147483647)
    W = torch.randn((27, 27), generator=g, requires_grad=True)


    # TODO 3: One-hot encode inputs into xenc
    # - Convert xs with F.one_hot(xs, num_classes=27) and cast to .float() so
    #   it can matmul with float32 W -> shape (num, 27).
    # - Tip: xs never changes, so you can compute xenc once before the loop.
    xenc = F.one_hot(xs, num_classes=27).float()

    # TODO 4: Gradient descent loop (~100 steps, lr = 50)
    # - Forward pass (Softmax by hand):
    #     logits = xenc @ W                       -> (num, 27)
    #     counts = logits.exp()                   -> (num, 27) ("fake counts")
    #     probs  = counts / counts.sum(1, keepdim=True)  -> (num, 27)
    # - Vectorized NLL loss + L2 regularization:
    #     Pluck predicted prob for each true target ys via paired indexing
    #     (torch.arange(num), ys), take negative mean log, then add small L2
    #     penalty 0.01 * (W ** 2).mean() (acts like (N+1) smoothing by pulling
    #     W gently toward 0 / uniform probabilities).
    # - Print the loss periodically (should drop from ~3.76 to ~2.48 with reg,
    #   matching bigram.py's ~2.454 baseline).
    # - Backward pass: reset W.grad = None, then call loss.backward().
    # - Update: nudge W.data by -lr * W.grad.
    lr = 50
    for i in range(101):
        # forward pass
        logits = xenc @ W
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdim = True)

        # compute loss
        loss = -probs[torch.arange(n), ys].log().mean() + 0.01 * (W**2).mean()

        if not i % 20:
            print(f"{i=}, {loss.item()=}")

        # backward
        W.grad = None
        loss.backward()
        W.data += lr * -W.grad



    # TODO 5: Sample 5 names from the trained W
    # - Reset g = torch.Generator().manual_seed(2147483647).
    # - For each name, start at ix = 0 and loop until ix == 0:
    #   one-hot encode torch.tensor([ix]) -> float -> @ W -> exp -> normalize
    #   -> torch.multinomial(..., num_samples=1, replacement=True, generator=g).
    # - Compare the generated names against bigram.py!
    g = torch.Generator().manual_seed(2147483647)
    with torch.no_grad:
        for _ in range(5):
            out = []
            ix = 0
            while True:
                xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
                counts = (xenc @ W).exp()
                p = counts / counts.sum(1, keepdim=True)
                ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
                out.append(itos[ix])
                if ix ==0 :
                    break
            print("".join(out))


