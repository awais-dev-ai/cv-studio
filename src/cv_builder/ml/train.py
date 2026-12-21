"""Leak-free JD-grouped cross-validated training pipeline for the local Job Fit model."""

from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from cv_builder.config import load_config, resolve_path
from cv_builder.ml.features import (
    PairwiseFeatureExtractor,
    bounded_scale,
    compute_structured_matrix,
    logit,
)
from cv_builder.ml.text_clean import extract_jd_core, normalize_text, text_group_hash


def _extractor_from_config(ml_cfg: dict[str, Any], seed: int) -> PairwiseFeatureExtractor:
    return PairwiseFeatureExtractor(
        word_max_features=int(ml_cfg.get("word_max_features", 20000)),
        unigram_max_features=int(ml_cfg.get("unigram_max_features", 15000)),
        char_max_features=int(ml_cfg.get("char_max_features", 12000)),
        svd_word_components=int(ml_cfg.get("svd_word_components", 96)),
        svd_char_components=int(ml_cfg.get("svd_char_components", 48)),
        svd_damping_eps=float(ml_cfg.get("svd_damping_eps", 0.08)),
        seed=seed,
    )


def _fit_mlp_ensemble(
    X_train: np.ndarray, y_train: np.ndarray, ml_cfg: dict[str, Any], base_seed: int
) -> list[MLPClassifier]:
    hidden = tuple(int(v) for v in ml_cfg.get("mlp_hidden_layers", [160, 64]))
    alpha = float(ml_cfg.get("mlp_alpha", 5.0))
    max_iter = int(ml_cfg.get("mlp_max_iter", 120))
    n_seeds = int(ml_cfg.get("mlp_seeds", 5))
    models: list[MLPClassifier] = []
    for offset in range(n_seeds):
        clf = MLPClassifier(
            hidden_layer_sizes=hidden,
            alpha=alpha,
            max_iter=max_iter,
            early_stopping=True,
            random_state=base_seed + offset,
        )
        clf.fit(X_train, y_train)
        clf.coefs_ = [w.astype(np.float32) for w in clf.coefs_]
        clf.intercepts_ = [b.astype(np.float32) for b in clf.intercepts_]
        clf._optimizer = None
        models.append(clf)
    return models


def _fit_hgb(S_train: np.ndarray, y_train: np.ndarray, ml_cfg: dict[str, Any], seed: int) -> HistGradientBoostingClassifier:
    clf = HistGradientBoostingClassifier(
        max_iter=int(ml_cfg.get("hgb_max_iter", 200)),
        max_depth=int(ml_cfg.get("hgb_max_depth", 4)),
        learning_rate=float(ml_cfg.get("hgb_learning_rate", 0.04)),
        min_samples_leaf=int(ml_cfg.get("hgb_min_samples_leaf", 30)),
        l2_regularization=float(ml_cfg.get("hgb_l2_regularization", 4.0)),
        random_state=seed,
    )
    clf.fit(S_train, y_train)
    return clf


def _prepare_unique_split(
    resumes: list[str], jds: list[str], taxonomy_path: str | None
) -> tuple[list[str], list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    uniq_r = list(dict.fromkeys(resumes))
    uniq_j = list(dict.fromkeys(jds))
    r_map = {text: idx for idx, text in enumerate(uniq_r)}
    j_map = {text: idx for idx, text in enumerate(uniq_j)}
    r_idx = np.fromiter((r_map[text] for text in resumes), dtype=np.int32, count=len(resumes))
    j_idx = np.fromiter((j_map[text] for text in jds), dtype=np.int32, count=len(jds))
    uniq_rn = [normalize_text(text) for text in uniq_r]
    uniq_jn = [normalize_text(text) for text in uniq_j]
    uniq_jc = [extract_jd_core(text) for text in uniq_jn]
    struct = compute_structured_matrix(uniq_rn, uniq_jn, r_idx, j_idx, taxonomy_path)
    return uniq_rn, uniq_jn, uniq_jc, r_idx, j_idx, struct


def _select_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, 0.0
    for threshold in np.arange(0.30, 0.71, 0.02):
        score = float(f1_score(y_true, probs >= threshold, zero_division=0))
        if score > best_f1:
            best_f1, best_t = score, float(threshold)
    return round(best_t, 3)


def train_job_fit_model(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train the calibrated pairwise Job Fit bundle with JD-grouped OOF stacking and save to disk."""
    t0 = time.time()
    cfg = config or load_config()
    seed = int(cfg.get("seed", 42))
    paths = cfg.get("paths", {})
    ml_cfg = cfg.get("ml", {})

    data_path = resolve_path(str(paths.get("ml_data_dir", "data/ml"))) / "train.parquet"
    model_path = resolve_path(str(paths.get("job_fit_model", "models/job_fit/pipeline.joblib")))
    reports_dir = resolve_path(str(paths.get("ml_reports_dir", "reports/ml")))
    tax_path = str(resolve_path(str(paths.get("skills_taxonomy", "configs/skills_taxonomy.json"))))

    raw = pq.read_table(data_path).to_pydict()
    resumes, jds, labels = raw["resume_text"], raw["job_description_text"], raw["label"]
    y = np.array([0 if lbl == "No Fit" else 1 for lbl in labels], dtype=int)

    uniq_rn, uniq_jn, uniq_jc, r_idx, j_idx, struct = _prepare_unique_split(resumes, jds, tax_path)
    z_clip = float(ml_cfg.get("z_clip_scale", 3.5))
    scalar_boost = float(ml_cfg.get("scalar_boost", 1.8))
    n_folds = int(ml_cfg.get("cv_folds", 5))

    groups = np.array([text_group_hash(jd) for jd in jds])
    gkf = GroupKFold(n_splits=n_folds)
    oof_mlp = np.zeros(len(y), dtype=np.float64)
    oof_hgb = np.zeros(len(y), dtype=np.float64)

    for fold, (tr_i, va_i) in enumerate(gkf.split(np.zeros(len(y)), y, groups)):
        f_ru = [uniq_rn[i] for i in sorted(set(r_idx[tr_i].tolist()))]
        f_ju = [uniq_jn[i] for i in sorted(set(j_idx[tr_i].tolist()))]
        f_ext = _extractor_from_config(ml_cfg, seed + fold).fit(f_ru, f_ju)
        f_cache = f_ext.precompute_unique(uniq_rn, uniq_jn, uniq_jc)
        S_tr, X_tr = f_ext.assemble_pairs(f_cache, r_idx, j_idx, struct, tr_i)
        S_va, X_va = f_ext.assemble_pairs(f_cache, r_idx, j_idx, struct, va_i)

        f_scaler = StandardScaler().fit(X_tr)
        X_tr_n = bounded_scale(f_scaler, X_tr, z_clip_scale=z_clip, scalar_boost=scalar_boost)
        X_va_n = bounded_scale(f_scaler, X_va, z_clip_scale=z_clip, scalar_boost=scalar_boost)

        f_mlps = _fit_mlp_ensemble(X_tr_n, y[tr_i], ml_cfg, seed + fold * 10)
        f_hgb = _fit_hgb(S_tr, y[tr_i], ml_cfg, seed)
        oof_mlp[va_i] = logit(np.mean([m.predict_proba(X_va_n)[:, 1] for m in f_mlps], axis=0))
        oof_hgb[va_i] = logit(f_hgb.predict_proba(S_va)[:, 1])

    oof_meta = np.column_stack([oof_mlp, oof_hgb])
    calibrator = LogisticRegression(alpha=float(ml_cfg.get("calibrator_alpha", 10.0)), max_iter=500)
    calibrator.fit(oof_meta, y)
    oof_probs = calibrator.predict_proba(oof_meta)[:, 1]
    opt_threshold = _select_f1_threshold(y, oof_probs)

    ext = _extractor_from_config(ml_cfg, seed).fit(uniq_rn, uniq_jn)
    cache = ext.precompute_unique(uniq_rn, uniq_jn, uniq_jc)
    S_full, X_full = ext.assemble_pairs(cache, r_idx, j_idx, struct, np.arange(len(y)))
    scaler = StandardScaler().fit(X_full)
    X_full_n = bounded_scale(scaler, X_full, z_clip_scale=z_clip, scalar_boost=scalar_boost)

    mlps = _fit_mlp_ensemble(X_full_n, y, ml_cfg, seed)
    hgb = _fit_hgb(S_full, y, ml_cfg, seed)

    bundle = {
        "extractor": ext,
        "scaler": scaler,
        "mlps": mlps,
        "hgb": hgb,
        "calibrator": calibrator,
        "z_clip_scale": z_clip,
        "scalar_boost": scalar_boost,
        "threshold": opt_threshold,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)

    oof_pred = (oof_probs >= 0.5).astype(int)
    metrics = {
        "train_rows": int(len(y)),
        "unique_resumes": int(len(uniq_rn)),
        "unique_jds": int(len(uniq_jn)),
        "cv_folds": n_folds,
        "oof_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "oof_accuracy_at_50": round(float(accuracy_score(y, oof_pred)), 4),
        "oof_f1_at_50": round(float(f1_score(y, oof_pred)), 4),
        "oof_precision_at_50": round(float(precision_score(y, oof_pred)), 4),
        "oof_recall_at_50": round(float(recall_score(y, oof_pred)), 4),
        "oof_f1_at_opt": round(float(f1_score(y, oof_probs >= opt_threshold)), 4),
        "oof_opt_threshold": opt_threshold,
        "oof_brier": round(float(brier_score_loss(y, oof_probs)), 4),
        "calibrator_coefs": [round(float(v), 4) for v in calibrator.coef_[0]],
        "artifact_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "train_seconds": round(time.time() - t0, 1),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "train_oof_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    """CLI entry point to train the Job Fit model and print OOF validation metrics."""
    metrics = train_job_fit_model()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
