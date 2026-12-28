# Job Fit Dataset (`cnamuangtoun/resume-job-description-fit`)

## Source & Schema

- **Hugging Face Dataset:** `cnamuangtoun/resume-job-description-fit`
- **Local Directory:** `data/ml/` (`train.parquet`, `test.parquet`), configured via `paths.ml_data_dir` in `configs/config.yaml`.
- **Columns:**
  - `resume_text` (`string`): full candidate resume text
  - `job_description_text` (`string`): full job posting text
  - `label` (`string`): three-tier fit annotation (`No Fit`, `Potential Fit`, `Good Fit`)

## Split & Class Distribution

| Split | Rows | Unique Resumes | Unique JDs | `No Fit` | `Potential Fit` | `Good Fit` |
|---|---|---|---|---|---|---|
| `train.parquet` | 6,241 | 642 | 280 | 3,143 (50.4%) | 1,556 (24.9%) | 1,542 (24.7%) |
| `test.parquet` | 1,759 | 477 | 71 | 857 (48.7%) | 444 (25.2%) | 458 (26.0%) |

- **Median length:** ~618 words per resume, ~328 words per job description.
- **Official split structure:** `0 / 71` shared JDs and `0 / 1,759` shared pairs between `train.parquet` and `test.parquet` (`476 / 477` test resumes appear paired with different JDs in train). The official test set therefore measures generalization to completely unseen job descriptions.
- **Validation grouping:** To mirror this structure with zero leakage, internal cross-validation (`cv_folds: 5`) uses `GroupKFold` grouped by normalized JD hash.

## Target Formulation

- **Binary Fit Target:** `No Fit -> 0`, `Potential Fit / Good Fit -> 1` (50.4% negative / 49.6% positive in train; 48.7% / 51.3% in test).
- **UI Output:** Calibrated probability `P(Fit) × 100%` paired with deterministic canonical `present` / `missing` skills from `configs/skills_taxonomy.json`.
- **Monotonicity Check:** Evaluation verifies that predicted match scores remain ordered across all three raw tiers (`No Fit < Potential Fit < Good Fit`).

## Text Hygiene Observations

- Raw texts contain PDF-extraction artifacts (invisible zero-width/non-breaking spaces and ~28 glued CamelCase word boundaries per resume) plus EEO/benefits boilerplate in job descriptions.
- `cv_builder.ml.text_clean.normalize_text` and `extract_jd_core` normalize these deterministically at both training and inference time while preserving technical tokens (`JavaScript`, `PostgreSQL`, `FastAPI`, etc.).

## Reproducible Download

```powershell
.\.venv\Scripts\python -m cv_builder.ml.download
```
