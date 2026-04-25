"""
Behavioral feature extraction for coordination detection.

Computes per-account features from raw tweet-level data:
  - follower_count (log-transformed)
  - following_count (log-transformed)
  - posting time entropy + peak hour
  - hashtag count, unique hashtag ratio
  - url count
  - mention count

Also provides pairwise Jaccard similarity utilities for hashtags and URLs.

Usage:
    from src.behavioral import build_behavioral_features, jaccard_sets

    df_feats = build_behavioral_features(df_raw)   # tweet-level raw df
"""

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy


# ---------------------------------------------------------------------------
# Per-account behavioral features
# ---------------------------------------------------------------------------

def _hour_entropy(times: pd.Series) -> float:
    """Shannon entropy of hourly posting distribution (0–23)."""
    if len(times) == 0:
        return 0.0
    counts = np.bincount(times.dt.hour, minlength=24).astype(float)
    if counts.sum() == 0:
        return 0.0
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(scipy_entropy(probs))


def _peak_hour(times: pd.Series) -> int:
    """Hour of day (0–23) with most posts."""
    if len(times) == 0:
        return -1
    counts = np.bincount(times.dt.hour, minlength=24)
    return int(counts.argmax())


def _list_col_stats(series: pd.Series):
    """
    Given a column of numpy arrays (hashtags, urls, mentions),
    return (mean_count_per_tweet, unique_count_total) per account.
    """
    flat = []
    counts = []
    for val in series:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            counts.append(0)
            continue
        items = list(val) if hasattr(val, "__iter__") else []
        items = [str(x).lower().strip() for x in items if x]
        counts.append(len(items))
        flat.extend(items)
    mean_count = float(np.mean(counts)) if counts else 0.0
    unique_count = len(set(flat))
    return mean_count, unique_count


def build_behavioral_features(
    df: pd.DataFrame,
    tweet_cap: int = 500,
) -> pd.DataFrame:
    """
    Aggregate raw tweet-level df into per-account behavioral features.

    Parameters
    ----------
    df : tweet-level dataframe (must include post_time, hashtags, urls,
         account_mentions, follower_count, following_count, accountid, is_control)
    tweet_cap : max tweets per account (consistent with preprocessing pipeline)

    Returns
    -------
    DataFrame with one row per account and columns:
        accountid, is_control,
        log_followers, log_following,
        time_entropy, peak_hour,
        mean_hashtags_per_tweet, unique_hashtags,
        mean_urls_per_tweet,
        mean_mentions_per_tweet,
        hashtag_set  (frozenset, for Jaccard — not a numeric feature)
    """
    df = df[~df["is_repost"]].copy()
    df = df.groupby("accountid").head(tweet_cap).reset_index(drop=True)

    records = []
    for acct_id, grp in df.groupby("accountid"):
        is_control = grp["is_control"].iloc[0]

        # follower / following (take first value — constant per account)
        followers = grp["follower_count"].iloc[0]
        following = grp["following_count"].iloc[0]
        log_followers = float(np.log1p(max(followers, 0)))
        log_following = float(np.log1p(max(following, 0)))

        # posting time
        times = grp["post_time"].dropna()
        t_entropy = _hour_entropy(times)
        t_peak = _peak_hour(times)

        # hashtags
        ht_mean, ht_unique = _list_col_stats(grp["hashtags"])
        ht_set = frozenset(
            str(x).lower().strip()
            for arr in grp["hashtags"].dropna()
            for x in (arr if hasattr(arr, "__iter__") else [])
            if x
        )

        # urls
        url_mean, _ = _list_col_stats(grp["urls"])

        # mentions
        mention_mean, _ = _list_col_stats(grp["account_mentions"])

        records.append(
            {
                "accountid": acct_id,
                "is_control": is_control,
                "log_followers": log_followers,
                "log_following": log_following,
                "time_entropy": t_entropy,
                "peak_hour": t_peak,
                "mean_hashtags_per_tweet": ht_mean,
                "unique_hashtags": ht_unique,
                "mean_urls_per_tweet": url_mean,
                "mean_mentions_per_tweet": mention_mean,
                "hashtag_set": ht_set,
            }
        )

    return pd.DataFrame(records)


def get_numeric_feature_cols():
    """Return the numeric column names produced by build_behavioral_features."""
    return [
        "log_followers",
        "log_following",
        "time_entropy",
        "peak_hour",
        "mean_hashtags_per_tweet",
        "unique_hashtags",
        "mean_urls_per_tweet",
        "mean_mentions_per_tweet",
    ]


# ---------------------------------------------------------------------------
# Pairwise similarity utilities
# ---------------------------------------------------------------------------

def jaccard_sets(a: frozenset, b: frozenset) -> float:
    """Jaccard similarity between two frozensets."""
    if not a and not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union > 0 else 0.0


def pairwise_jaccard_matrix(sets: list) -> np.ndarray:
    """
    Compute pairwise Jaccard similarity for a list of frozensets.
    Returns (n x n) float matrix.
    For large n, use sampled pairs instead.
    """
    n = len(sets)
    mat = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            v = jaccard_sets(sets[i], sets[j])
            mat[i, j] = v
            mat[j, i] = v
    np.fill_diagonal(mat, 1.0)
    return mat
