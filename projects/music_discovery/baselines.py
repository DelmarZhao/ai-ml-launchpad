import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix  # useful for TODO 4.2

from data import Cols, prepare_data
from metrics import evaluate_recommendations


class GlobalPopularityBaseline:
    """B0: Recommend the most popular unseen artists (same order for everyone)."""

    def fit(self, train_df: pd.DataFrame, num_artists: int) -> None:
        # TODO 4.1a: Compute an array `self.scores` of length (num_artists + 1)
        # holding each artist's unique train listener count (index 0 pad = -np.inf).
        # Why: Floor baseline proving popularity alone ignores the long tail.
        # APIs: train_df.groupby(Cols.ARTIST_IDX)[Cols.USER_IDX].nunique(), np.full
        raise NotImplementedError("Implement TODO 4.1a: GlobalPopularityBaseline.fit")

    def recommend(
        self,
        user_ids: list[int],
        train_artists_by_user: dict[int, set[int]],
        k: int = 10,
    ) -> dict[int, list[int]]:
        # TODO 4.1b: For each user, copy self.scores, apply Seen-Item Masking
        # (set scores[seen] = -np.inf), and return the top-k artist indices.
        # APIs: np.copy, np.argsort(...)
        raise NotImplementedError("Implement TODO 4.1b: GlobalPopularityBaseline.recommend")


class ItemCoOccurrenceBaseline:
    """B1: Classic cosine-normalized artist-artist co-occurrence recommender."""

    def fit(self, train_df: pd.DataFrame, num_artists: int) -> None:
        # TODO 4.2a: Build a binary user x artist matrix M from train_df, compute
        # co-occurrence S = M.T @ M, cosine-normalize by sqrt(pop_i * pop_j),
        # and zero the diagonal (an artist shouldn't recommend itself).
        # Store `self.sim` (shape: (num_artists + 1, num_artists + 1)).
        # Why: Classic 2000s non-neural baseline your PyTorch net must beat.
        # APIs: csr_matrix, matrix multiply @, .toarray(), np.sqrt, np.fill_diagonal
        raise NotImplementedError("Implement TODO 4.2a: ItemCoOccurrenceBaseline.fit")

    def recommend(
        self,
        user_ids: list[int],
        train_artists_by_user: dict[int, set[int]],
        k: int = 10,
    ) -> dict[int, list[int]]:
        # TODO 4.2b: For each user, sum the similarity rows of their seen train
        # artists, mask seen artists and index 0 to -np.inf, and return top-k.
        # APIs: self.sim[seen_list].sum(axis=0), np.argsort(...)
        raise NotImplementedError("Implement TODO 4.2b: ItemCoOccurrenceBaseline.recommend")


def _print_results(name: str, res: dict[str, float], k: int) -> None:
    print(
        f"{name:22s} | R@{k}={res[f'recall@{k}']:.4f} | "
        f"TailR@{k}={res[f'tail_recall@{k}']:.4f} | "
        f"NDCG@{k}={res[f'ndcg@{k}']:.4f} | "
        f"MRR@{k}={res[f'mrr@{k}']:.4f} | "
        f"Cov={res['coverage']:.4f}"
    )


if __name__ == "__main__":
    k = 10
    data = prepare_data()
    num_artists = len(data.artist_to_idx)
    eval_users = list(data.val_targets_by_user.keys())

    for name, model in [
        ("B0 GlobalPopularity", GlobalPopularityBaseline()),
        ("B1 ItemCoOccurrence", ItemCoOccurrenceBaseline()),
    ]:
        model.fit(data.train, num_artists)
        preds = model.recommend(eval_users, data.train_artists_by_user, k=k)
        res = evaluate_recommendations(
            preds, data.val_targets_by_user, data.is_tail_artist, num_artists, k=k
        )
        _print_results(name, res, k)
