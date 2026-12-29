import math

import numpy as np


def recall_at_k(preds: list[int], targets: set[int], k: int = 10) -> float:
    # TODO 3.1: Return fraction of targets found in preds[:k] (0.0 if targets is empty).
    # Why: Measures whether the recommender surfaced the user's true discoveries.
    # APIs: set(preds[:k]) & targets, len(...)
    if not targets or k <= 0:
        return 0.0
    
    return len(set(preds[:k]) & targets) / len(targets)


def ndcg_at_k(preds: list[int], targets: set[int], k: int = 10) -> float:
    # TODO 3.2: Return normalized DCG@k (0.0 if targets is empty).
    # A hit at 1-indexed rank r scores 1 / log2(r + 1); divide by ideal DCG
    # for min(len(targets), k) hits at ranks 1..m.
    # Why: Rewards ranking true discoveries near #1 instead of #10.
    # APIs: math.log2, enumerate(preds[:k], start=1), sum(...)

    if not targets or k <= 0:
        return 0.0

    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(targets), k) + 1))
    dcg = sum(1.0 / math.log2(r + 1) for r, pred in enumerate(preds[:k], start=1) if pred in targets)

    return dcg / idcg


def mrr_at_k(preds: list[int], targets: set[int], k: int = 10) -> float:
    # TODO 3.3: Return 1 / rank for the first hit in preds[:k] (1-indexed), or 0.0.
    # Why: Captures how far down the list a user scrolls to find their first hit.
    # APIs: enumerate(preds[:k], start=1)
    if not targets or k <= 0:
        return 0.0
    for r, pred in enumerate(preds[:k], start=1):
        if pred in targets:
            return 1.0 / r
    return 0.0


def evaluate_recommendations(
    preds_by_user: dict[int, list[int]],
    targets_by_user: dict[int, set[int]],
    is_tail_artist: np.ndarray,
    num_artists: int,
    k: int = 10,
) -> dict[str, float]:
    # TODO 3.4: Loop over each user in targets_by_user (skip if targets is empty):
    # - Overall: score preds[:k] against targets using recall_at_k, ndcg_at_k, mrr_at_k.
    # - Long-tail slice: filter targets using is_tail_artist[a]; if non-empty, score
    #   the same preds[:k] against tail_targets with recall_at_k and ndcg_at_k.
    # - Coverage: track unique artist IDs recommended in preds[:k] across users / num_artists.
    # Return dict with keys: f"recall@{k}", f"ndcg@{k}", f"mrr@{k}",
    # f"tail_recall@{k}", f"tail_ndcg@{k}", "coverage" (0.0 if a list is empty).
    # APIs: dict.get(...), set.update(...), np.mean(...)
    recommended_artists = set()
    recalls = []
    ndcgs = []
    mrrs = []

    # In addition to tracking how our predictions surfaced user's ground-truth targets,
    # we want to score specifically how well the long-tail/nugu artists were surfaced
    # to avoid the model from just learning to recommend popular artists
    # the coverage metric also helps measure this.
    tail_recalls = []
    tail_ndcgs = []

    for user, targets in targets_by_user.items():
        if not targets:
            continue
        preds = preds_by_user.get(user, [])
        recommended_artists.update(preds[:k])
        recalls.append(recall_at_k(preds, targets, k))
        ndcgs.append(ndcg_at_k(preds, targets, k))
        mrrs.append(mrr_at_k(preds, targets, k))

        tail_targets = {a for a in targets if is_tail_artist[a]}
        if tail_targets:
            tail_recalls.append(recall_at_k(preds, tail_targets, k))
            tail_ndcgs.append(ndcg_at_k(preds, tail_targets, k))

    def _mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return {
        f"recall@{k}": _mean(recalls),
        f"ndcg@{k}": _mean(ndcgs),
        f"mrr@{k}": _mean(mrrs),
        f"tail_recall@{k}": _mean(tail_recalls),
        f"tail_ndcg@{k}": _mean(tail_ndcgs),
        "coverage": len(recommended_artists) / num_artists if num_artists else 0.0,
    }

def _run_toy_tests() -> None:
    is_tail = np.zeros(11, dtype=bool)
    is_tail[6:] = True  # artists 6..10 are long-tail

    preds = {
        0: [2, 6, 3, 4],  # hits #1 (head) and #2 (tail)
        1: [1, 3, 5, 7],  # hits #4 (tail)
        2: [1, 2, 3, 4],  # misses {9} (tail)
    }
    targets = {
        0: {2, 6},
        1: {7},
        2: {9},
    }

    res = evaluate_recommendations(preds, targets, is_tail, num_artists=10, k=4)
    expected = {
        "recall@4": 2.0 / 3.0,
        "ndcg@4": (1.0 + 1.0 / math.log2(5) + 0.0) / 3.0,
        "mrr@4": (1.0 + 0.25 + 0.0) / 3.0,
        "tail_recall@4": 2.0 / 3.0,
        "tail_ndcg@4": (1.0 / math.log2(3) + 1.0 / math.log2(5) + 0.0) / 3.0,
        "coverage": 0.7,
    }
    for key, exp_val in expected.items():
        got = res[key]
        assert math.isclose(got, exp_val, rel_tol=1e-6), f"{key}: expected {exp_val:.6f}, got {got:.6f}"
    print("All toy metric tests passed!")
    for key, val in res.items():
        print(f"  {key:14s}: {val:.4f}")


if __name__ == "__main__":
    _run_toy_tests()
