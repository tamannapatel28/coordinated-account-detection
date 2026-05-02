# Detecting Coordinated Information Operations on Social Media

**Team:** Tasnim Chowdhury, Tamanna Patel, Ruth Taddesse  
**Course:** Deep Learning (Spring 2026)

## Overview

This project detects coordinated information operations (IO) on Twitter using the IRA (Internet Research Agency) dataset released by Twitter. We approach the problem at two levels:

1. **Account-level binary classification** — Is an account an IO operator or legitimate?
2. **Coordination detection** — Do accounts behave together as a coordinated network?

We progress from TF-IDF baselines through fine-tuned DistilBERT to graph-based coordination analysis.

## Dataset

- **Russia 1 + Russia 2** (~35k accounts, ~4.7M tweets) — primary train/test split
- **Russia 3** (~580 accounts) — out-of-distribution cross-campaign evaluation

These datasets were acquired from the **Internet Research Agency (IRA) Twitter collection** hosted on Zenodo - they are not included in this repo due to Twitter Terms of Service restrictions.

The raw parquet files can be requested and downloaded from https://zenodo.org/records/14189061 - they should be placed in `data/parquets/` following this structure:

```
data/parquets/
├── russia 1/
│   └── Russia_1_part_*.parquet
├── Russia_2_*.parquet
└── Russia_3.gzip.parquet
```

## Setup

### Conda (recommended)

```bash
git clone https://github.com/tchowdhury30/dl-m2.git
cd dl-m2
```

```bash
conda env create -f environment.yml
conda activate dl-m2
```

```bash
jupyter notebook
```

Note: First install may take a few minutes due to PyTorch and dependencies.

---

### If Jupyter is missing

```bash
pip install notebook ipykernel
python -m ipykernel install --user --name dl-m2
```

In Jupyter:
Kernel → Change Kernel → dl-m2

---

### Pip alternative (less reliable)

Requires Python 3.10 or 3.11:

```bash
pip install torch torchvision torchaudio
```

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook
```

## Project Structure

```
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory data analysis
│   ├── 02_binary_baselines.ipynb # TF-IDF + frozen sentence-transformer baselines
│   ├── 03_finetuned.ipynb        # Fine-tuned DistilBERT (run on Colab)
│   └── 04_coordination.ipynb     # M3: coordination detection, clustering, calibration
├── src/
│   ├── preprocess.py             # Data loading, cleaning, train/test split
│   ├── features.py               # TF-IDF and sentence-transformer embeddings
│   └── behavioral.py             # Per-account behavioral feature extraction
├── outputs/                      # Generated plots and result summaries
│   ├── results_summary.md        # M2 model comparison table
│   ├── m3_results_summary.txt    # M3 full results
│   ├── colab_*.parquet           # Preprocessed account-level train/test splits (cached)
│   └── behavioral_*.parquet      # Per-account behavioral features (cached)
├── docs/
│   └── decisions.md              # Running log of every significant technical decision and why
├── scripts/
│   └── prep_for_colab.py         # Generates colab_*.parquet files locally for Colab upload
└── requirements.txt
```

## Running the Notebooks

Run notebooks in order. Each notebook caches its outputs to `outputs/` so subsequent runs are fast.

| Notebook | What it does | Runtime | Cached outputs included |
|----------|-------------|---------|------------------------|
| `01_eda.ipynb` | Dataset statistics, class balance, language distribution | ~2 min | — |
| `02_binary_baselines.ipynb` | TF-IDF + LR, frozen ST + LR, confusion matrices, SHAP | ~10 min | — |
| `03_finetuned.ipynb` | Fine-tune DistilBERT EN + multilingual (requires GPU) | ~2 hrs on Colab | — |
| `04_coordination.ipynb` | Behavioral features, pairwise classifier, HDBSCAN, Louvain, calibration, ablation | ~30 min (first run), ~5 min (cached) | `outputs/colab_*.parquet`, `outputs/behavioral_*.parquet` |

For `03_finetuned.ipynb`, use Google Colab with a GPU runtime. The fine-tuned model checkpoints are saved to Google Drive.

**Skipping to notebook 04?** The preprocessed account-level splits (`outputs/colab_train_en.parquet`, `colab_test_en.parquet`, etc.) and behavioral feature tables (`outputs/behavioral_train.parquet`, `outputs/behavioral_r3.parquet`) are included in the repo. You can run `04_coordination.ipynb` directly without re-running notebooks 01–02. Sentence-transformer embeddings (`.npy`, ~600 MB) are not included — notebook 04 will recompute them on first run and cache locally.

## Key Results

### Binary IO Detection (Primary Test Set — R1+R2)

| Model | Macro F1 | IO F1 |
|-------|----------|-------|
| Fine-tuned DistilBERT (EN) | **0.950** | **0.920** |
| Fine-tuned DistilBERT (multilingual) | **0.950** | 0.900 |
| TF-IDF + LR (ALL languages) | 0.944 | 0.902 |
| TF-IDF + LR (EN only) | 0.942 | 0.900 |
| Frozen ST + LR (EN) | 0.851 | 0.750 |

### Coordination Detection (M3)

| Method | Result |
|--------|--------|
| Pairwise coordination classifier | ROC-AUC 0.815, IO pair F1 0.59 |
| HDBSCAN clustering | ARI -0.05, NMI 0.025 (3 clusters, 31.5% noise) |
| Louvain community detection | ARI 0.016, NMI 0.114 — community #274: 34 accounts, 100% IO |
| Feature ablation — best single signal | `time_entropy` (+0.043 IO F1 over text) |
| Text + all behavioral features | Macro F1 0.912, IO F1 0.850 |
| Platt calibration (low-prevalence) | Macro F1 0.942 → 0.951 |

### Cross-Campaign OOD (Russia 3)

All models struggle on R3 (Arabic-dominant, only 5 IO accounts). Multilingual fine-tuning helps slightly (IO F1 0.15 vs 0.00 for English-only DistilBERT).

## Reproducibility Notes

- Random seed: `42` throughout
- Train/test split: stratified 80/20 at account level
- Tweet cap: 500 tweets per account
- Minimum 50 words after aggregation
- Cached embeddings (`.npy`) and preprocessed splits (`.parquet`) are gitignored due to size; regenerate by running notebooks in order
