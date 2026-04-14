# M2 Results Summary

## Dataset
- Train/Test: R1+R2 combined, stratified 80/20 account-level split
  - EN condition: 10,842 train / 2,711 test accounts
  - ALL condition: 20,228 train / 5,058 test accounts
- OOD eval: Russia_3 (R3) — different campaign, Arabic-dominant
  - EN: 178 accounts (2 IO), ALL: 360 accounts (3 IO)

## Model Comparison (Primary Test Set)

| Model | macro_F1 | IO F1 | Accuracy |
|-------|----------|-------|----------|
| Fine-tuned DistilBERT EN | **0.950** | **0.920** | 0.980 |
| Fine-tuned DistilBERT Multi | **0.950** | 0.900 | 0.980 |
| TF-IDF ALL + LR | 0.944 | 0.902 | 0.976 |
| TF-IDF EN + LR | 0.942 | 0.900 | 0.973 |
| Frozen ST EN + LR | 0.851 | 0.750 | 0.918 |
| Frozen ST ALL + LR | 0.798 | 0.662 | 0.889 |

## R3 OOD Results (Cross-campaign generalization)

| Model | macro_F1 | IO F1 |
|-------|----------|-------|
| TF-IDF EN | 0.569 | 0.167 |
| TF-IDF ALL | 0.548 | 0.118 |
| Frozen ST EN | 0.460 | 0.048 |
| Frozen ST ALL | 0.478 | 0.057 |
| Fine-tuned DistilBERT EN | 0.490 | 0.000 |
| Fine-tuned DistilBERT Multi | 0.570 | 0.150 |

## Key Findings
1. Fine-tuning beats frozen embeddings — end-to-end training gains ~10 macro F1 points over ST baseline
2. TF-IDF surprisingly strong — beats frozen ST on primary test (0.944 vs 0.851)
3. R3 OOD is hard for all models — IO F1 near 0; R3 has only 2-3 IO accounts and is Arabic-dominant
4. Multilingual fine-tuning helps OOD slightly (0.15 vs 0.00 IO F1 on R3)

## Output Files
- `cm_tfidf_en_primary.png` — TF-IDF EN confusion matrix (primary)
- `cm_tfidf_all_primary.png` — TF-IDF ALL confusion matrix (primary)
- `cm_tfidf_en_r3.png` — TF-IDF EN confusion matrix (R3 OOD)
- `cm_tfidf_all_r3.png` — TF-IDF ALL confusion matrix (R3 OOD)
- `cm_st_en_primary.png` — Frozen ST EN confusion matrix (primary)
- `cm_st_all_primary.png` — Frozen ST ALL confusion matrix (primary)
- `cm_st_en_r3.png` — Frozen ST EN confusion matrix (R3 OOD)
- `cm_st_all_r3.png` — Frozen ST ALL confusion matrix (R3 OOD)
- `tfidf_features_en.png` — Top TF-IDF features (EN), explainability
- `tfidf_features_all.png` — Top TF-IDF features (ALL), explainability
- `eda_*.png` — EDA plots (class balance, language distribution, tweet counts)

## Fine-tuned Model Details (Colab)
- EN model: distilbert-base-uncased, 3 epochs, LR=2e-5, batch=32
- Multi model: distilbert-base-multilingual-cased, same config
- Saved to Google Drive: `MyDrive/dl-m2/outputs/model_distilbert_en/` and `model_distilbert_multi/`
- Attention visualizations on misclassified examples: `attn_misclassified_*.png` (on Drive)
