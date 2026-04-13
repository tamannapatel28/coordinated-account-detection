"""
Run this locally to generate aggregated train/test parquets for Colab fine-tuning.

Usage:
    cd /path/to/dl-m2
    python scripts/prep_for_colab.py

Outputs (saved to outputs/):
    colab_train_en.parquet   — English-only train accounts (~columns: accountid, post_text, is_control)
    colab_test_en.parquet    — English-only test accounts
    colab_train_all.parquet  — All-language train accounts
    colab_test_all.parquet   — All-language test accounts

Upload these four files to Google Drive before running 03_finetuned_colab.ipynb.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import (
    load_combined_r1r2, filter_and_clean,
    aggregate_by_account, get_train_test_split,
)

RANDOM_STATE = 42
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

print("Loading R1+R2 (full load — takes a few minutes)...")
df_raw = load_combined_r1r2("data/parquets")

# English-only
print("\nProcessing English-only condition...")
df_en  = filter_and_clean(df_raw, language='en')
df_agg_en = aggregate_by_account(df_en)
df_train_en, df_test_en = get_train_test_split(df_agg_en, random_state=RANDOM_STATE)

keep_cols = ['accountid', 'post_text', 'is_control', 'tweet_count']
df_train_en[keep_cols].to_parquet(f"{OUT_DIR}/colab_train_en.parquet", index=False)
df_test_en[keep_cols].to_parquet(f"{OUT_DIR}/colab_test_en.parquet",  index=False)
print(f"Saved: colab_train_en.parquet ({len(df_train_en):,} accounts)")
print(f"Saved: colab_test_en.parquet  ({len(df_test_en):,} accounts)")

# All languages
print("\nProcessing all-language condition...")
df_all = filter_and_clean(df_raw, language=None)
df_agg_all = aggregate_by_account(df_all)
df_train_all, df_test_all = get_train_test_split(df_agg_all, random_state=RANDOM_STATE)

df_train_all[keep_cols].to_parquet(f"{OUT_DIR}/colab_train_all.parquet", index=False)
df_test_all[keep_cols].to_parquet(f"{OUT_DIR}/colab_test_all.parquet",  index=False)
print(f"Saved: colab_train_all.parquet ({len(df_train_all):,} accounts)")
print(f"Saved: colab_test_all.parquet  ({len(df_test_all):,} accounts)")

# R3 (small, save both conditions)
from src.preprocess import load_parquet
df_r3_raw = load_parquet("data/parquets/Russia_3.gzip.parquet")

df_r3_en  = aggregate_by_account(filter_and_clean(df_r3_raw, language='en'))
df_r3_all = aggregate_by_account(filter_and_clean(df_r3_raw, language=None))

df_r3_en[keep_cols].to_parquet(f"{OUT_DIR}/colab_r3_en.parquet",  index=False)
df_r3_all[keep_cols].to_parquet(f"{OUT_DIR}/colab_r3_all.parquet", index=False)
print(f"\nSaved: colab_r3_en.parquet  ({len(df_r3_en):,} accounts)")
print(f"Saved: colab_r3_all.parquet ({len(df_r3_all):,} accounts)")

print("\nDone. Upload outputs/colab_*.parquet to Google Drive.")
