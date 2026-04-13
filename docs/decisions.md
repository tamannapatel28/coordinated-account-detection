# M2 Technical Decisions & Factors

Running log of every significant decision made in this project, why we made it, and what alternatives were considered.

---

## 1. Dataset Strategy

### Decision: Train on Russia_1 + Russia_2, Test on Russia_3

**Factors considered:**

| Dataset | Rows | Accounts | IO rate |
|---|---|---|---|
| Russia_1 | ~3.65M (74 parts) | 34,592 | 50% |
| Russia_2 | ~1.01M (21 parts) | 2,536 | 91% |
| Russia_3 | ~33k (1 file) | 785 | 4% |

- Russia_1 is the most balanced dataset (50/50 IO vs. control) — ideal for training a binary classifier without heavy resampling
- Russia_2 is 91% IO — too skewed alone, but adds scale when combined with R1
- Russia_3 is 4% IO — reflects a realistic real-world distribution, good held-out test
- Zero overlap between R2 and R3 (confirmed). R1 ∩ R3 = 3 accounts → dropped from train. R1 ∩ R2 = 198 accounts → keep R1 version, drop R2 duplicates.
- Using R3 as held-out test creates a **cross-dataset generalization** experiment — we train on one IO campaign distribution and test on another. This is a stronger research story than a simple 80/20 split.

**Alternatives rejected:**
- Russia_3 only: only 785 accounts, too small for transformer fine-tuning
- Russia_2 only: 91% IO, classifier won't learn legitimate account patterns well
- Random 80/20 across all data: loses the cross-campaign generalization angle

---

## 2. Language Strategy

### Decision: Run both English-only and multilingual as an ablation

**Factors considered:**
- Russia_2 language breakdown (part 1 sample): Russian 41%, English 36%, other 23%
- Russia_1 is similarly multilingual given the scale
- `all-MiniLM-L6-v2` is English-optimized — using it on Russian text produces poor embeddings
- `paraphrase-multilingual-MiniLM-L12-v2` covers 50+ languages including Russian, same architecture

**Decision:** Default pipeline uses `language=None` (all languages) with the multilingual model. English-only with `all-MiniLM-L6-v2` is run as an ablation in `02_binary_baselines.ipynb`.

**Why this matters for the report:** The comparison directly shows how much signal is lost by discarding non-English accounts — a concrete, motivated ablation rather than an arbitrary one.

---

## 3. Deduplication Logic

### Decision: Keep R1 version for accounts appearing in both R1 and R2

**Why R1 over R2:**
- R1 is larger (34,592 accounts vs 2,536) and better balanced (50% vs 91% IO)
- R1 tweets for overlapping accounts are more representative of the balanced distribution
- Keeping R2 tweets for these accounts would bias toward the 91% IO skew

**Implementation:** `load_combined_train()` in `src/preprocess.py` filters R2 rows where `accountid` is already in R1 before concatenating.

---

## 4. Repost Filtering

### Decision: Remove all reposts (`is_repost=True`) before aggregation

**Why:** Reposts reflect amplified content from other accounts, not original authorship. Since our task is stylometric classification (detecting authorial style), reposts add noise — the text belongs to someone else. This was validated in M1 where retweet removal was part of the preprocessing pipeline.

**Note:** The field is `is_repost` in all three datasets (not `is_retweet` as used in M1's IRA dataset).

---

## 5. Tweet Cap per Account

### Decision: Cap at 500 tweets per account before aggregation

**Why:** In M1, the top 10 accounts accounted for 26.6% of all tweets. Uncapped, high-volume accounts dominate TF-IDF vocabulary and skew embeddings. Capping at 500 was validated in M1: TF-IDF macro F1 improved from 0.83 → 0.87 after applying the cap.

**Tradeoff:** Some accounts have fewer than 500 tweets so the cap only affects the tail. Accounts below 50 words after aggregation are dropped entirely (insufficient stylistic signal).

---

## 6. Evaluation Design

### Decision: Macro F1 as primary metric, with per-class breakdown and confusion matrix

**Why macro F1:** Treats all classes equally regardless of size. With class imbalance (R3 is 4% IO), accuracy would be misleading — a model that always predicts "legitimate" would get 96% accuracy. Macro F1 penalizes this.

**Confusion matrix:** Required by professor feedback on M1. Highlights whether errors are false positives (legitimate flagged as IO) or false negatives (IO missed). In an IO detection context, false negatives (missed IO) are typically the more costly error.

**SHAP / coefficient analysis:** Required by professor feedback. For TF-IDF: top positive/negative LR coefficients per class. For transformer: LIME or attention visualization on misclassified examples.

---

## 7. Baseline Model Choices

### TF-IDF + Logistic Regression
- Fast, fully interpretable, no training time
- Captures vocabulary-level IO signals (specific political terms, hashtags, rhetorical phrases)
- `class_weight='balanced'` compensates for IO/control imbalance
- Unigrams + bigrams, top 10k features, min_df=2

### Frozen Sentence-Transformer + Logistic Regression
- Tests whether semantic representations outperform lexical matching
- No fine-tuning → fast inference, but M1 showed frozen ST slightly underperformed TF-IDF (macro F1 0.86 vs 0.87)
- Embeddings cached to `outputs/` (inference is slow on CPU)
- English condition: `all-MiniLM-L6-v2` | Multilingual condition: `paraphrase-multilingual-MiniLM-L12-v2`

### Fine-tuned Transformer (Phase 2, upcoming)
- Motivated by frozen ST underperforming TF-IDF in M1 — frozen weights are suboptimal
- Will train end-to-end on binary IO task
- Now viable because R1+R2 gives ~36k accounts of training data

---

## 8. Phase 3: Coordination Detection (upcoming)

### Planned approach
1. **Pairwise similarity:** cosine similarity on account-level embeddings → binary same-campaign classifier. Evaluated with F1.
2. **Behavioral signal fusion:** add `posting time` patterns, `hashtags` Jaccard overlap, `urls` overlap, `account_mentions` graph as features alongside text embeddings.
3. **Clustering:** HDBSCAN or Louvain community detection on similarity graph. Evaluated with ARI + NMI.
4. **Explainability:** feature ablation — which signals (text vs. timing vs. hashtags) drive cluster assignments.

**Available fields for behavioral signals:** `post_time`, `hashtags`, `urls`, `account_mentions`, `following_count`, `follower_count`, `account_creation_date` — all present in all three datasets.

---

## 9. Train/Test Split — Revised After EDA

### Decision: 80/20 stratified split on R1+R2; R3 as secondary OOD eval

**What the EDA revealed about R3:**
- Only **5 IO accounts** out of 785 total (after aggregation). With 5 test examples for the positive class, IO F1 is meaningless as a primary metric.
- **71.4% repost rate** — after filtering, R3 has only ~9,480 original posts from 785 accounts
- **Top language is Arabic**, not English — language distribution shift vs. train set (top lang: English)

**Revised approach:**
- Primary evaluation: stratified 80/20 split on R1+R2 at account level (~7k test accounts, ~3,500 IO)
- R3: secondary out-of-distribution eval — reported separately, acknowledged as a challenging real-world scenario (rare IO, different language distribution, different campaign)
- This is a stronger research story: proper held-out test + cross-campaign generalization check

**Implementation:** `get_train_test_split(df_agg)` in `src/preprocess.py` — stratified on `is_control`, operates on aggregated dataframe.

---

## 10. EDA Findings — Key Signals

### Class imbalance
- R3: 4.1% IO (5 accounts IO, 780 control after aggregation)
- R1+R2 sample: 48% IO — nearly balanced, confirms R1 is the right training backbone

### Repost rates
- R3: 71.4% reposts — only 28.6% original content
- R1+R2 sample: 42.7% reposts
- Repost filtering is essential — without it, the majority of text is not original authorship

### Tweet volume skew
- R1+R2 sample: mean 96 tweets/account, std 1694, max 99,874
- Top 10 accounts = **43.8% of all tweets** (worse than M1's 26.6%)
- 500-tweet cap is mandatory, not optional

### Follower count — strong behavioral signal
- R3 IO accounts: mean 2,029 followers
- R3 control accounts: mean 162,422 followers (~80x difference)
- Train IO accounts: mean 5,068 followers
- Train control accounts: mean 9,312 followers
- Follower count alone may be a strong feature — worth including in behavioral fusion (Phase 3)

### Null handling
- `post_language`: 4.18% null in train — `filter_and_clean` now drops these in all-language mode
- `in_reply_to_*`: ~94% null (expected — most tweets aren't replies)
- `account_profile_description`: 11-16% null — don't use as required feature

---

## Open Questions

- [ ] Should we subsample R1 for faster iteration, or use all 3.65M rows?
- [ ] For fine-tuning: use all of R1+R2 or just R1 (better balanced)?
- [ ] Coordination detection ground truth: are we treating same-dataset accounts as "coordinated" by definition, or do we need explicit puppetmaster labels?
- [ ] R3 OOD eval: how to present 5 IO accounts meaningfully — per-account results? qualitative analysis?
