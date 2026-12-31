import numpy as np
import pandas as pd
from scipy.sparse import csr_array

from data import Cols, prepare_data
from metrics import evaluate_recommendations


class GlobalPopularityBaseline:
    """B0: Recommend the most popular unseen artists (same order for everyone)."""

    def fit(self, train_df: pd.DataFrame, num_artists: int) -> None:
        # TODO 4.1a: Compute an array `self.scores` of length (num_artists + 1)
        # holding each artist's unique train listener count (index 0 pad = -np.inf).
        # Why: Floor baseline proving popularity alone ignores the long tail.
        # APIs: train_df.groupby(Cols.ARTIST_IDX)[Cols.USER_IDX].nunique(), np.full
        counts = train_df.groupby(Cols.ARTIST_IDX)[Cols.USER_IDX].nunique()
        self.scores = np.full(num_artists + 1, -np.inf)
        self.scores[counts.index] = counts.values



    def recommend(
        self,
        user_ids: list[int],
        train_artists_by_user: dict[int, set[int]],
        k: int = 10,
    ) -> dict[int, list[int]]:
        # TODO 4.1b: For each user, copy self.scores, apply Seen-Item Masking
        # (set scores[seen] = -np.inf), and return the top-k artist indices.
        # APIs: np.copy, np.argsort(...)
        recommendations = {}
        for user_id in user_ids:
            scores = np.copy(self.scores)
            for artist_id in train_artists_by_user[user_id]:
                scores[artist_id] = -np.inf
            recommendations[user_id] = [int(i) for i in np.argsort(scores, descending=True)[:k] if np.isfinite(scores[i])]
        return recommendations


class ItemCoOccurrenceBaseline:
    """B1: Classic cosine-normalized artist-artist co-occurrence recommender."""

    def fit(self, train_df: pd.DataFrame, num_artists: int) -> None:
        pairs = train_df[[Cols.USER_IDX, Cols.ARTIST_IDX]].drop_duplicates()
        num_users = int(train_df[Cols.USER_IDX].max()) + 1 # user_ids are 0 indexed, so add 1 to the max to get num_users
        ones = np.ones(len(pairs), dtype=float)

        # use a sparse binary matrix to store which user<>artist pairs we have in the listening log
        M = csr_array(
            (ones, (pairs[Cols.USER_IDX].to_numpy(), pairs[Cols.ARTIST_IDX].to_numpy())),
            shape=(num_users, num_artists + 1),
        )

        S = (M.T @ M).toarray() # num_artist x num_artist array where each cell stores #unique common listeners between them
        pop = np.diag(S) # stores the popularity/unique listener count for each artist

        # compute cosine similarity for all artist pairs and store in sim
        denom = np.maximum(np.sqrt(np.outer(pop, pop)), 1e-12)
        sim = S / denom
        np.fill_diagonal(sim, 0.0) # it's nicer if we dont consider every artist's most similar artist themselve.
        self.sim = sim

    def recommend(
        self,
        user_ids: list[int],
        train_artists_by_user: dict[int, set[int]],
        k: int = 10,
    ) -> dict[int, list[int]]:
        recommendations = {}
        for user_id in user_ids:
            seen = list(train_artists_by_user.get(user_id, set()))
            if not seen:
                recommendations[user_id] = []
                continue
            scores = self.sim[seen].sum(axis=0)
            scores[0] = -np.inf
            scores[seen] = -np.inf
            recommendations[user_id] = [
                int(i) for i in np.argsort(scores, descending=True)[:k] if np.isfinite(scores[i])
            ]
        return recommendations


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
