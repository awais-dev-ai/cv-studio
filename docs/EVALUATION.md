# Job Fit Model Evaluation

## Model Architecture

The local Job Fit scorer (`models/job_fit/pipeline.joblib`, **13.3 MB**) uses a pure `scikit-learn` + `joblib` pairwise pipeline with zero PyTorch or ONNX runtime dependencies:

1. **Text Cleaning (`cv_builder.ml.text_clean`):** Strips zero-width/non-breaking characters, splits glued CamelCase/punctuation boundaries while preserving technical tokens, and removes EEO/benefits boilerplate for core JD matching.
2. **Multi-View Pairwise Features (`cv_builder.ml.features`):**
   - Sublinear `float32` Word `(1, 2)` TF-IDF (`20,000` terms), Word `(1, 1)` TF-IDF (`15,000` terms), and Char `char_wb (4, 4)` TF-IDF (`12,000` terms)
   - Compact `float32` `TruncatedSVD` (`96` word + `48` char components) with damped L2 normalization (`eps=0.08`)
   - Cross-attention pooled CV word windows (`window=100, stride=60`) in 48-dim SVD space
   - Scale-invariant normalized BM25, IDF-weighted JD recall, and Top-10 / Top-25 rare-term weighted JD recall
   - Domain-overlap-gated structured signals (canonical skill F1, years gap, seniority gap, degree, certifications, length ratio) and overlap-gated asymmetric signed SVD differences `(u - v)`
   - Smooth bounded scaling (`tanh(z / 3.5) * 3.5`) with `1.8×` scalar weighting
3. **Calibrated Ensemble (`cv_builder.ml.train`):**
   - 5-seed `float32` `MLPClassifier(160, 64)` ensemble + 20-scalar `HistGradientBoostingClassifier`
   - Logistic/Platt meta-calibrator fitted strictly on 5-fold JD-grouped out-of-fold (OOF) logits (`seed: 42`)

## Validation & Official Held-Out Test Metrics

All vectorizers, SVD projections, scalers, base models, calibrator weights, and thresholds are fitted strictly inside training folds with zero JD leakage.

### 5-Fold JD-Grouped OOF Validation (`train.parquet`, `n = 6,241`, 280 JDs)

| Metric | Value |
|---|---|
| ROC-AUC | **0.7787** |
| Accuracy @ 0.50 | **71.01%** |
| Binary F1 @ 0.50 | **0.7167** (Precision `0.6961`, Recall `0.7385`) |
| Binary F1 @ OOF-opt (`0.34`) | **0.7425** |
| Brier Score | **0.1903** |
| Meta-Calibrator Coefs `[MLP5, HGB]` | `[0.4913, 0.0531]` |

### Official Held-Out Test Set (`test.parquet`, `n = 1,759`, 71 Unseen JDs, 0 Shared Pairs)

| Metric | Calibrated `@ 0.50` | OOF-Optimal `@ 0.34` |
|---|---|---|
| **ROC-AUC (All Pairs)** | **0.7715** | **0.7715** |
| **ROC-AUC (Good Fit vs. No Fit)** | **0.7839** | **0.7839** |
| **Accuracy** | **70.49%** | **68.85%** |
| **Binary F1** | **0.7172** | **0.7558** |
| **Precision / Recall** | `0.7053` / `0.7295` | `0.6319` / `0.9401` |
| **Brier Score** | **0.1924** | **0.1924** |
| **Confusion Matrix `[[TN, FP], [FN, TP]]`** | `[[582, 275], [244, 658]]` | `[[363, 494], [54, 848]]` |

### Monotonicity Across Raw Three-Tier Labels (`test.parquet`)

| Raw Label | Mean Predicted Match Score |
|---|---|
| `No Fit` (`n = 857`) | **39.3%** |
| `Potential Fit` (`n = 444`) | **58.8%** |
| `Good Fit` (`n = 458`) | **60.6%** |

## Runtime Footprint

- **Serialized Artifact (`models/job_fit/pipeline.joblib`):** **13.3 MB**
- **Median Single-Pair CPU Latency (full 600-word resumes):** **~92 ms** (short/medium CVs: ~50 ms)

## Input Validation Gate (Production Safeguard)

Before running `score_bundle()`, `cv_builder.ml.job_fit.validate_job_description()` applies a deterministic 3-layer gate (thresholds configured under `ml:` in `configs/config.yaml`) so random characters, symbol dumps, repeated words, or non-job text are rejected inline instead of returning an uninformative classifier prior:

1. **Structure:** `>= 40` chars, `>= 4` alphabetic words, `>= 3` unique words, `>= 55%` alphabetic ratio.
2. **Skill fast-pass:** Passes immediately when canonical skills are extracted from `configs/skills_taxonomy.json`.
3. **Vocabulary & job-signal check:** Requires `>= 3` recognized model terms (`>= 30%` vocabulary ratio in `w11`) and `>= 2` job-posting signal words.

This safeguard runs strictly before inference and does **not** alter the trained artifact or any `test.parquet` metrics above.

## Reproducing Results

```powershell
.\.venv\Scripts\python -m cv_builder.ml.download
.\.venv\Scripts\python -m cv_builder.ml.train
.\.venv\Scripts\python -m cv_builder.ml.evaluate
```

Machine-readable reports are written to `reports/ml/train_oof_metrics.json` and `reports/ml/evaluation.json`.
