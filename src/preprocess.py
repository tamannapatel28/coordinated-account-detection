"""
Preprocessing pipeline for IO detection datasets.

Dataset layout:
  data/parquets/russia 1/Russia_1_part_*.gzip.parquet  (74 parts, ~3.65M rows)
  data/parquets/Russia_2_part_*.gzip.parquet           (21 parts, ~1.01M rows)
  data/parquets/Russia_3.gzip.parquet                  (single file, ~33k rows)

Train/test split decision (updated):
  - Primary train/test: stratified 80/20 split on R1+R2 combined (account-level)
    → R1 has ~34k accounts, 50/50 IO balance — gives ~7k test accounts with real IO coverage
  - R3: secondary out-of-distribution eval (different campaign, Arabic-dominant, 5 IO accounts)
    → reported separately as a cross-dataset generalization check
  - R1 ∩ R2 = 198 accounts → keep R1 version, drop R2 duplicates
  - R1/R2 ∩ R3 = 3 accounts → dropped from R1+R2 to prevent leakage into R3 eval
"""

import glob
import pandas as pd
from sklearn.model_selection import train_test_split


def load_parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_parquet_dir(dir_path: str, pattern: str = "*.parquet") -> pd.DataFrame:
    """
    Load and concatenate all parquet files matching pattern in dir_path.
    Works for any multi-part dataset directory.
    """
    paths = sorted(glob.glob(f"{dir_path}/{pattern}"))
    if not paths:
        raise FileNotFoundError(f"No parquet files found at {dir_path}/{pattern}")
    print(f"Loading {len(paths)} files from {dir_path}...")
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def load_combined_r1r2(data_dir: str = "data/parquets") -> pd.DataFrame:
    """
    Load Russia_1 + Russia_2 deduplicated, with R3 accounts removed.
    Returns raw tweet-level dataframe ready for filter_and_clean().

    Dedup logic:
      - R1 ∩ R2 (198 accounts): keep R1 version, drop R2 copies
      - R1/R2 ∩ R3 (3 accounts): drop from combined to prevent R3 leakage
    """
    df_r1 = load_parquet_dir(f"{data_dir}/russia 1", pattern="*.parquet")
    df_r2 = load_parquet_dir(data_dir, pattern="Russia_2_*.parquet")
    df_r3 = load_parquet(f"{data_dir}/Russia_3.gzip.parquet")

    r3_accounts = set(df_r3["accountid"].unique())
    r1_accounts = set(df_r1["accountid"].unique())

    df_r2 = df_r2[~df_r2["accountid"].isin(r1_accounts)]
    df = pd.concat([df_r1, df_r2], ignore_index=True)
    df = df[~df["accountid"].isin(r3_accounts)]

    print(
        f"R1+R2 combined: {len(df):,} rows | "
        f"{df['accountid'].nunique():,} accounts | "
        f"IO rate: {(~df['is_control']).mean():.3f}"
    )
    return df.reset_index(drop=True)


def get_train_test_split(
    df_agg: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Stratified 80/20 account-level split on aggregated dataframe.
    Returns (df_train, df_test).
    Stratified on is_control to preserve IO/control ratio in both splits.
    """
    train_idx, test_idx = train_test_split(
        df_agg.index,
        test_size=test_size,
        stratify=df_agg["is_control"],
        random_state=random_state,
    )
    df_train = df_agg.loc[train_idx].reset_index(drop=True)
    df_test = df_agg.loc[test_idx].reset_index(drop=True)

    print(
        f"Train: {len(df_train):,} accounts | IO rate: {(~df_train['is_control']).mean():.3f}\n"
        f"Test:  {len(df_test):,} accounts  | IO rate: {(~df_test['is_control']).mean():.3f}"
    )
    return df_train, df_test


def filter_and_clean(df: pd.DataFrame, language: str = None) -> pd.DataFrame:
    """
    Remove reposts, nulls, and optionally filter to a single language.

    language=None  → keep all languages (default, for multilingual model)
    language='en'  → English-only ablation (for all-MiniLM-L6-v2)

    Also drops rows with null post_language when language filter is active,
    and drops null post_language rows that would break groupby aggregation.
    """
    df = df.dropna(subset=["post_text", "is_control", "accountid"])
    df = df[~df["is_repost"]]
    if language:
        df = df[df["post_language"] == language]
    else:
        # Drop rows where language is null — can't reliably embed these
        df = df.dropna(subset=["post_language"])
    return df.reset_index(drop=True)


def aggregate_by_account(
    df: pd.DataFrame,
    tweet_cap: int = 500,
    min_words: int = 50,
) -> pd.DataFrame:
    """
    Aggregate tweets per account into a single text blob.

    tweet_cap: max tweets per account. EDA showed top 10 accounts = 43.8% of
               all tweets in sample (max 99,874 tweets). Cap is critical.
    min_words: drop accounts with too little text after aggregation.
    """
    df = df.groupby("accountid").head(tweet_cap).reset_index(drop=True)

    agg = (
        df.groupby("accountid")
        .agg(
            post_text=("post_text", lambda x: " ".join(x.dropna())),
            is_control=("is_control", "first"),
            post_language=("post_language", "first"),
            follower_count=("follower_count", "mean"),
            following_count=("following_count", "mean"),
            tweet_count=("post_text", "count"),
        )
        .reset_index()
    )

    agg = agg[agg["post_text"].str.split().str.len() >= min_words]
    return agg.reset_index(drop=True)


def get_binary_labels(df: pd.DataFrame) -> pd.Series:
    """Return integer labels: 1=IO account, 0=control/legitimate."""
    return (~df["is_control"]).astype(int)
