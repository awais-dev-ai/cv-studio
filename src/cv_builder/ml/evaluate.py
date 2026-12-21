"""Held-out evaluation CLI for the trained Job Fit pipeline on official test.parquet."""

from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from cv_builder.config import load_config, resolve_path
from cv_builder.ml.features import compute_structured_matrix, score_bundle
from cv_builder.ml.text_clean import extract_jd_core, normalize_text


def _metrics_at_threshold(
    y_true: np.ndarray, probs: np.ndarray, threshold: float, raw_labels: list[str]
) -> dict[str, Any]:
    pred = (probs >= threshold).astype(int)
    label_arr = np.array(raw_labels)
    tiers = {
        tier: round(float(probs[label_arr == tier].mean() * 100.0), 1)
        for tier in ("No Fit", "Potential Fit", "Good Fit")
        if (label_arr == tier).any()
    }
    clean_mask = (label_arr == "No Fit") | (label_arr == "Good Fit")
    auc_clean = (
        float(roc_auc_score((label_arr[clean_mask] == "Good Fit").astype(int), probs[clean_mask]))
        if clean_mask.any()
        else 0.0
    )
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "roc_auc_good_vs_no": round(auc_clean, 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
        "mean_score_by_tier": tiers,
    }


def evaluate_job_fit_model(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate the serialized Job Fit bundle on held-out test.parquet and write reports/ml/evaluation.json."""
    cfg = config or load_config()
    paths = cfg.get("paths", {})
    test_path = resolve_path(str(paths.get("ml_data_dir", "data/ml"))) / "test.parquet"
    model_path = resolve_path(str(paths.get("job_fit_model", "models/job_fit/pipeline.joblib")))
    reports_dir = resolve_path(str(paths.get("ml_reports_dir", "reports/ml")))
    tax_path = str(resolve_path(str(paths.get("skills_taxonomy", "configs/skills_taxonomy.json"))))

    bundle = joblib.load(model_path)
    extractor = bundle["extractor"]

    raw = pq.read_table(test_path).to_pydict()
    resumes, jds, labels = raw["resume_text"], raw["job_description_text"], raw["label"]
    y_test = np.array([0 if lbl == "No Fit" else 1 for lbl in labels], dtype=int)

    uniq_r = list(dict.fromkeys(resumes))
    uniq_j = list(dict.fromkeys(jds))
    r_map = {text: idx for idx, text in enumerate(uniq_r)}
    j_map = {text: idx for idx, text in enumerate(uniq_j)}
    r_idx = np.fromiter((r_map[text] for text in resumes), dtype=np.int32, count=len(resumes))
    j_idx = np.fromiter((j_map[text] for text in jds), dtype=np.int32, count=len(jds))

    uniq_rn = [normalize_text(text) for text in uniq_r]
    uniq_jn = [normalize_text(text) for text in uniq_j]
    uniq_jc = [extract_jd_core(text) for text in uniq_jn]
    struct = compute_structured_matrix(uniq_rn, uniq_jn, r_idx, j_idx, tax_path)

    cache = extractor.precompute_unique(uniq_rn, uniq_jn, uniq_jc)
    scalars, full = extractor.assemble_pairs(cache, r_idx, j_idx, struct, np.arange(len(y_test)))
    probs = score_bundle(bundle, scalars, full)

    latencies_ms: list[float] = []
    for sample_idx in range(min(15, len(resumes))):
        t0 = time.perf_counter()
        s_one, x_one = extractor.transform_single(resumes[sample_idx], jds[sample_idx], taxonomy_path=tax_path)
        _ = score_bundle(bundle, s_one, x_one)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    opt_t = float(bundle.get("threshold", 0.5))
    report = {
        "test_rows": int(len(y_test)),
        "unique_test_resumes": int(len(uniq_r)),
        "unique_test_jds": int(len(uniq_j)),
        "artifact_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "median_single_pair_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else 0.0,
        "at_calibrated_50": _metrics_at_threshold(y_test, probs, 0.50, labels),
        "at_oof_opt_threshold": _metrics_at_threshold(y_test, probs, opt_t, labels),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """CLI entry point to evaluate the trained Job Fit pipeline on held-out test.parquet."""
    report = evaluate_job_fit_model()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
