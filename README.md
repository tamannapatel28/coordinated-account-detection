# Detecting Coordinated Accounts on Twitter

If a thousand accounts post about the same story, how do you tell a coordinated campaign from a thousand people reacting to the news?

We analyzed **4.7 million tweets** to see whether we could identify accounts involved in influence operations and find groups that behaved alike.

On new accounts from familiar campaigns, multilingual DistilBERT edged out a simple word-based classifier by **0.006 macro F1**. On a different campaign, DistilBERT’s score dropped from **0.950 to 0.570**.

`Python` · `PyTorch` · `Hugging Face Transformers` · `scikit-learn` · `NetworkX`

[Classification results](outputs/results_summary.md) · [Coordination results](outputs/m3_results_summary.txt) · [Team repository](https://github.com/tchowdhury30/dl-m2)

## Team & contributions

**Tasnim Chowdhury, Tamanna Patel and Ruth Taddesse** contributed equally to this project for the Deep Learning course at AIT Budapest in Spring 2026.

- **Data engineering.** We cleaned the tweets, grouped them by account and checked for overlap between datasets.
- **Machine learning.** We trained baseline classifiers, fine-tuned DistilBERT and tested how well the models transferred to a new campaign.
- **Network analysis.** We compared account pairs and explored groups using HDBSCAN and Louvain community detection.

## How it works

```mermaid
flowchart TD
    A["Group tweets by account"] --> B["Account text"]
    A --> C["Posting hours and follower counts"]
    B --> D["Classify individual accounts"]
    B --> E["Compare text embeddings"]
    E --> F["Score account pairs"]
    C --> F
    E --> G["Build a similarity graph"]
    G --> H["Find communities with Louvain"]
```

## What we found

### Could the model recognize a new campaign?

We removed reposts and kept up to 500 tweets per account. We trained on 80% of the accounts in the Russia 1 and Russia 2 datasets and tested on the remaining 20%. Splitting by account kept any one account’s tweets from appearing in both sets. We reserved Russia 3 for a separate test.

We scored the models across all languages using **macro F1**, which gives equal weight to the operator and control classes.

| Model | Held-out accounts (5,058) | New campaign (360) |
| --- | ---: | ---: |
| Fine-tuned multilingual DistilBERT | **0.950** | **0.570** |
| TF-IDF + logistic regression | 0.944 | 0.548 |
| Frozen sentence embeddings + logistic regression | 0.798 | 0.478 |

Most posts in the new campaign were in Arabic. Only **3 of 360 accounts** in that test carried the operator label, so even one miss mattered. We’d need more campaigns to isolate the effects of language, topic and class balance.

### How much did posting habits tell us?

We added one behavioral feature at a time to a classifier using English sentence embeddings. The most useful addition was **posting-hour entropy**, which measures how spread out an account’s activity is across the hours of the day.

F1 for the operator class rose from **0.763** with text alone to **0.806** with posting-hour entropy and **0.850** with all behavioral features.

![Macro F1 and operator-class F1 across combinations of text and behavioral features](outputs/ablation_signals.png)

### Could we find groups of related accounts?

We sampled 200,000 account pairs and used text similarity, posting patterns and follower counts to score them. Logistic regression reached **0.815 ROC AUC** on held-out pairs.

We counted a pair as positive when the dataset labeled both accounts as operators. That gave us a way to flag pairs for investigation, but it couldn’t establish whether they worked together.

Separately, we connected accounts whose text embeddings had a cosine similarity above 0.70. Louvain found one community of **34 accounts**, all labeled operators. Across the full graph, communities aligned only weakly with the labels (adjusted Rand index of 0.016).

## What we’d test next

- **Unseen accounts.** An account could appear in both training and validation pairs. We’d split accounts before forming pairs to see how the model handles entirely new accounts.
- **Shared links and timing.** We’d check how often the same accounts share identical links seconds apart and compare that with what happens during breaking news.

## Getting started

<details>
<summary>Set up the environment and run the notebooks</summary>

Create the Python 3.11 environment from the repository root.

```bash
conda env create -f environment.yml
conda activate dl-m2
```

For a full run, check that the following files are present. The [Zenodo collection](https://zenodo.org/records/14189193) lists each dataset and explains how to request access.

| Dataset | Expected path |
| --- | --- |
| Russia 1 | `data/parquets/russia 1/Russia_1_part_*.gzip.parquet` |
| Russia 2 | `data/parquets/Russia_2_part_*.gzip.parquet` |
| Russia 3 | `data/parquets/Russia_3.gzip.parquet` |

If the account splits are missing from `outputs/`, rebuild them from the repository root.

```bash
python scripts/prep_for_colab.py
```

Start Jupyter with `jupyter notebook` and open the notebooks in `notebooks/`.

| Notebook | Purpose |
| --- | --- |
| [01 · Explore the data](notebooks/01_eda.ipynb) | Inspect class balance, languages and posting volume. |
| [02 · Train the baselines](notebooks/02_binary_baselines.ipynb) | Keep `SAMPLE_ONLY = False` to generate the full English embeddings needed by notebook 04. |
| [03 · Fine-tune DistilBERT](notebooks/03_finetuned.ipynb) | Run the English experiment, preferably on a GPU. The [saved results](outputs/results_summary.md) also document the separate multilingual run. |
| [04 · Analyze coordination](notebooks/04_coordination.ipynb) | Run after notebook 02 to score pairs, explore communities and compare behavioral features. |

</details>

## Data & acknowledgements

We used the Russia 1, 2 and 3 datasets from [*Labeled Datasets for Research on Information Operations*](https://arxiv.org/abs/2411.10609) by Seckin et al. The [dataset collection](https://zenodo.org/records/14189193) lists the [CC BY-NC-ND 4.0 license](https://creativecommons.org/licenses/by-nc-nd/4.0/) and access conditions.
