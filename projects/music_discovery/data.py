from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)

DATA_PATH = Path(__file__).parent / "data" / "lastfm-dataset-50.snappy.parquet"


class Cols:
    USER = "user_id"
    TIME = "timestamp"
    ARTIST_ID = "artist_id"
    ARTIST_NAME = "artist_name"
    TRACK_NAME = "track_name"
    # Canonical columns added during Step 2
    ARTIST = "artist"
    USER_IDX = "user_idx"
    ARTIST_IDX = "artist_idx"


@dataclass
class PreparedData:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    artist_to_idx: dict[str, int]  # 1-indexed; 0 reserved for padding
    idx_to_artist: dict[int, str]
    user_to_idx: dict[str, int]
    train_artists_by_user: dict[int, set[int]]
    val_targets_by_user: dict[int, set[int]]   # new artists only
    test_targets_by_user: dict[int, set[int]]  # new artists only
    is_tail_artist: np.ndarray  # bool (num_artists + 1,); index 0 = False


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df.sort_values([Cols.USER, Cols.TIME]).reset_index(drop=True)


def inspect_dataset(df: pd.DataFrame) -> None:
    print(f"Shape: {df.shape}")
    print(f"\nDtypes:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isna().sum()}")
    print(f"\nDate range: {df[Cols.TIME].min()} -> {df[Cols.TIME].max()}")

    preview_cols = [Cols.USER, Cols.TIME, Cols.ARTIST_NAME, Cols.TRACK_NAME]
    print(f"\nSample rows:\n{df[preview_cols].head(5)}")

    # Fallback to normalized artist name when MusicBrainz UUID is missing
    canonical_artist = df[Cols.ARTIST_ID].fillna(
        df[Cols.ARTIST_NAME].str.lower().str.strip()
    )
    print(f"\nUnique users: {df[Cols.USER].nunique()}")
    print(f"Unique artist_name: {df[Cols.ARTIST_NAME].nunique()}")
    print(f"Unique artist_id (non-null): {df[Cols.ARTIST_ID].nunique()}")
    print(f"Unique canonical artists: {canonical_artist.nunique()}")

    listeners_per_artist = (
        df.groupby(Cols.ARTIST_NAME)[Cols.USER]
        .nunique()
        .sort_values(ascending=False)
    )
    total_artists = len(listeners_per_artist)
    one_listener = (listeners_per_artist == 1).sum()
    five_plus = (listeners_per_artist >= 5).sum()

    print(f"\nTop 10 artists (by unique listeners):\n{listeners_per_artist.head(10)}")
    print(f"\nLong-tail skew:")
    print(f"  1 listener only : {one_listener} ({one_listener / total_artists:.1%})")
    print(f"  >= 5 listeners  : {five_plus} ({five_plus / total_artists:.1%})")

    sample_tail = listeners_per_artist[
        listeners_per_artist.between(2, 4)
    ].sample(5, random_state=42)
    print(f"\nSample long-tail artists (2-4 listeners):\n{sample_tail}")

    # Consecutive repeat-artist check (the trap we want to avoid in eval)
    prev_artist = df.groupby(Cols.USER)[Cols.ARTIST_NAME].shift(1)
    valid = prev_artist.notna()
    repeat_rate = (df.loc[valid, Cols.ARTIST_NAME] == prev_artist.loc[valid]).mean()
    print(f"\nConsecutive repeat-artist rate: {repeat_rate:.1%}")


def clean_and_normalize(df: pd.DataFrame) -> pd.DataFrame:
    # TODO 2.1: Drop rows missing user/artist/timestamp, normalize artist_name
    # (strip + lower) into Cols.ARTIST, and drop blank artist strings.
    # Why: Keeps niche artists missing MusicBrainz UUIDs without splitting them.
    # APIs: df.dropna(subset=[...]), .str.strip(), .str.lower(), df.assign(...)
    raise NotImplementedError("Implement TODO 2.1: clean_and_normalize")


def k_core_filter(
    df: pd.DataFrame,
    min_artist_users: int = 3,
    min_user_plays: int = 10,
) -> pd.DataFrame:
    # TODO 2.2: Loop until row count stops changing, keeping only artists with
    # >= min_artist_users unique listeners and users with >= min_user_plays plays.
    # Why: Removes unlearnable 1-listener noise while keeping the real long tail
    # (use min_artist_users=3 on the 50-user sandbox; 10-15 on ListenBrainz).
    # APIs: while True, df.groupby(...)[...].nunique(), df.groupby(...).size(), .isin(...)
    raise NotImplementedError("Implement TODO 2.2: k_core_filter")


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # TODO 2.3: Sort globally by Cols.TIME ascending and slice into (train, val, test).
    # Why: Prevents temporal leakage (never predicting past plays from future listens).
    # APIs: df.sort_values(...), df.iloc[...], .copy()
    raise NotImplementedError("Implement TODO 2.3: chronological_split")


def prepare_data(
    path: Path = DATA_PATH,
    min_artist_users: int = 3,
    min_user_plays: int = 10,
) -> PreparedData:
    # TODO 2.4: Build the full PreparedData bundle from raw Parquet:
    # - Run clean_and_normalize -> k_core_filter -> chronological_split.
    # - Map train users (0..U-1) and artists (1..N; 0 = pad) into Cols.USER_IDX
    #   and Cols.ARTIST_IDX; filter val/test to IDs seen in train.
    # - Build is_tail_artist strictly from train counts (top 20% = False, bottom 80% = True).
    # - Build train_artists_by_user and zero-repeat val_targets_by_user / test_targets_by_user.
    # - Assert zero temporal leakage and zero overlap between train and eval targets.
    # APIs: enumerate(..., start=1), Series.map(...), np.zeros(..., dtype=bool),
    #       np.quantile(...), Python set difference (-), assert
    raise NotImplementedError("Implement TODO 2.4: prepare_data")


if __name__ == "__main__":
    df = load_raw()
    inspect_dataset(df)

    # Uncomment once TODOs 2.1-2.4 are done:
    # data = prepare_data()
    # print(f"\nPrepared: train={len(data.train)}, val={len(data.val)}, test={len(data.test)}")
    # print(f"Users={len(data.user_to_idx)}, Artists={len(data.artist_to_idx)}, Tail={data.is_tail_artist.sum()}")
