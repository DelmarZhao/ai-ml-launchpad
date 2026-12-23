from pathlib import Path

import torch

from viz import plot_bigram_counts

if __name__ == "__main__":
    words = (Path(__file__).parent / "names.txt").read_text().splitlines()
    # print(len(words), words[:5])

    # TODO: build sorted vocab and stoi / itos mappings
    vocab = set(c for w in words for c in w)
    vocab = sorted(list(vocab))

    vocab = ["."] + vocab
    stoi = { c:i for i, c in enumerate(vocab) }

    itos = {i:c for c,i in stoi.items()}
    # print(stoi)
    # print(itos)

    # TODO: populate the bigram count tensor N (using torch.zeros)
    N = torch.zeros(27, 27, dtype=torch.int32)
    for w in words:
        w = ["."] + list(w) + ["."]
        for c1, c2 in zip(w, w[1:]):
            i1, i2 = stoi[c1], stoi[c2]
            N[i1, i2] += 1

    # TODO: visualize N by calling plot_bigram_counts(N, itos)
    #plot_bigram_counts(N, itos)

    # TODO: normalize rows of N into probability matrix P
    P = (N + 1).float() #smooth model with n+1 to prevent infinite loss on 0 counts
    P /= P.sum(1, keepdim=True)
    
    # TODO: sample names using torch.Generator().manual_seed(2147483647) and torch.multinomial
    g = torch.Generator().manual_seed(2147483647)
    for _ in range(5):
        out = []
        idx = 0
        while True:
            p = P[idx]
            idx = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
            out.append(itos[idx])
            if idx == 0:
                break

        print("".join(out))
    
    # compute negative log loss
    log_likelihood = 0
    n = 0

    for w in words:
        w = ["."] + list(w) + ["."]
        for c1, c2 in zip(w, w[1:]):
            i1, i2 = stoi[c1], stoi[c2]
            log_likelihood += torch.log(P[i1, i2])
            n += 1
    
    nll = -log_likelihood
    print(f'{nll/n:.4f}')

