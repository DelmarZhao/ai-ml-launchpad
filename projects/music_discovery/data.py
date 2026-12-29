from pathlib import Path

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


if __name__ == "__main__":
    df = load_raw()
    inspect_dataset(df)
