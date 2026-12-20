"""Leak-free multi-view pairwise NLP, SVD, BM25, and structured feature extractor for Job Fit."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from cv_builder.ml.taxonomy import extract_skills
from cv_builder.ml.text_clean import (
    chunk_words,
    estimate_seniority,
    extract_certs,
    extract_degree,
    extract_jd_core,
    extract_years_cv,
    extract_years_jd,
    normalize_text,
)

SCALAR_COUNT = 20


def damped_l2_norm(matrix: np.ndarray, eps: float = 0.08) -> np.ndarray:
    """Normalize rows with a minimum norm floor so near-zero OOD inputs do not amplify noise."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, eps)).astype(np.float32)


def bounded_scale(
    scaler: StandardScaler,
    features: np.ndarray,
    *,
    z_clip_scale: float = 3.5,
    scalar_boost: float = 1.8,
) -> np.ndarray:
    """Standardize features and smoothly bound extreme z-scores via tanh while boosting overlap scalars."""
    scaled = scaler.transform(features).astype(np.float32)
    bounded = (np.tanh(scaled / z_clip_scale) * z_clip_scale).astype(np.float32)
    bounded[:, :SCALAR_COUNT] *= float(scalar_boost)
    return bounded


def _doc_meta(text: str, *, is_jd: bool, taxonomy_path: str | None) -> tuple[set[str], float, float, int, set[int], int]:
    years = extract_years_jd(text) if is_jd else extract_years_cv(text)
    return (
        set(extract_skills(text, taxonomy_path)),
        years,
        estimate_seniority(text),
        extract_degree(text),
        extract_certs(text),
        max(1, len(text.split())),
    )


def compute_structured_matrix(
    uniq_resumes: list[str],
    uniq_jds: list[str],
    r_idx: np.ndarray,
    j_idx: np.ndarray,
    taxonomy_path: str | None = None,
) -> np.ndarray:
    """Compute 7 structured skill, experience, seniority, education, cert, and length-ratio signals."""
    cv_meta = [_doc_meta(text, is_jd=False, taxonomy_path=taxonomy_path) for text in uniq_resumes]
    jd_meta = [_doc_meta(text, is_jd=True, taxonomy_path=taxonomy_path) for text in uniq_jds]
    out = np.zeros((len(r_idx), 7), dtype=np.float32)
    for i in range(len(r_idx)):
        cv_s, cv_y, cv_sen, cv_deg, cv_c, cv_len = cv_meta[r_idx[i]]
        jd_s, jd_y, jd_sen, jd_deg, jd_c, jd_len = jd_meta[j_idx[i]]
        inter = len(cv_s & jd_s)
        s_rec = (inter / len(jd_s)) if jd_s else 0.0
        s_prec = (inter / len(cv_s)) if cv_s else 0.0
        s_f1 = (2.0 * s_rec * s_prec / (s_rec + s_prec)) if (s_rec + s_prec) > 0 else 0.0
        y_gap = (cv_y - jd_y) if jd_y >= 0 else 0.0
        meets_y = 1.0 if (jd_y < 0 or cv_y >= jd_y) else 0.0
        sen_gap = cv_sen - jd_sen
        deg_match = 0.5 if jd_deg == 0 else (1.0 if cv_deg >= jd_deg else 0.0)
        cert_match = 0.5 if not jd_c else (len(cv_c & jd_c) / len(jd_c))
        len_ratio = min(5.0, float(cv_len / jd_len))
        out[i] = [s_f1, y_gap, meets_y, sen_gap, deg_match, cert_match, len_ratio]
    return out


class PairwiseFeatureExtractor:
    """Multi-view Word/Char TF-IDF + float32 SVD + Cross-Attention + BM25 pairwise feature pipeline."""

    def __init__(
        self,
        *,
        word_max_features: int = 20000,
        unigram_max_features: int = 15000,
        char_max_features: int = 12000,
        char_min_df: int = 8,
        svd_word_components: int = 96,
        svd_char_components: int = 48,
        svd_damping_eps: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.svd_damping_eps = float(svd_damping_eps)
        self.attn_dim = min(48, int(svd_word_components))
        self.w12 = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=word_max_features,
            sublinear_tf=True, stop_words="english", dtype=np.float32,
        )
        self.w11 = TfidfVectorizer(
            ngram_range=(1, 1), min_df=2, max_features=unigram_max_features,
            sublinear_tf=True, stop_words="english", dtype=np.float32,
        )
        self.c4 = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(4, 4), min_df=char_min_df, max_features=char_max_features,
            sublinear_tf=True, dtype=np.float32,
        )
        self.svd_w = TruncatedSVD(n_components=svd_word_components, random_state=seed)
        self.svd_c = TruncatedSVD(n_components=svd_char_components, random_state=seed)
        self.avg_cv_len = 500.0

    def fit(self, uniq_resumes_norm: list[str], uniq_jds_norm: list[str]) -> "PairwiseFeatureExtractor":
        """Fit all vectorizers and SVD projections strictly on training-fold texts."""
        corpus = list(dict.fromkeys([*uniq_resumes_norm, *uniq_jds_norm]))
        m12 = self.w12.fit_transform(corpus)
        self.w11.fit(corpus)
        mc4 = self.c4.fit_transform(corpus)
        self.svd_w.fit(m12)
        self.svd_c.fit(mc4)
        self.svd_w.components_ = self.svd_w.components_.astype(np.float32)
        self.svd_c.components_ = self.svd_c.components_.astype(np.float32)
        self.avg_cv_len = float(np.mean([len(r.split()) for r in uniq_resumes_norm])) if uniq_resumes_norm else 500.0
        return self

    def precompute_unique(
        self, uniq_resumes_norm: list[str], uniq_jds_norm: list[str], uniq_jds_core: list[str]
    ) -> dict[str, Any]:
        """Vectorize unique resumes and JDs once for fast pairwise batch assembly."""
        w12_r = self.w12.transform(uniq_resumes_norm)
        w12_j = self.w12.transform(uniq_jds_norm)
        w12_jc = self.w12.transform(uniq_jds_core)
        w11_r = self.w11.transform(uniq_resumes_norm)
        w11_j = self.w11.transform(uniq_jds_norm)
        c4_r = self.c4.transform(uniq_resumes_norm)
        c4_j = self.c4.transform(uniq_jds_norm)

        eps = self.svd_damping_eps
        sw_r = damped_l2_norm(self.svd_w.transform(w12_r), eps)
        sw_j = damped_l2_norm(self.svd_w.transform(w12_j), eps)
        sw_jc = damped_l2_norm(self.svd_w.transform(w12_jc), eps)
        sc_r = damped_l2_norm(self.svd_c.transform(c4_r), eps)
        sc_j = damped_l2_norm(self.svd_c.transform(c4_j), eps)

        chunks: list[str] = []
        slices: list[tuple[int, int]] = []
        for text in uniq_resumes_norm:
            start = len(chunks)
            chunks.extend(chunk_words(text, window=100, stride=60))
            slices.append((start, len(chunks)))
        attn_dim = getattr(self, "attn_dim", min(48, sw_r.shape[1]))
        w_chk = self.w12.transform(chunks)
        s_chk = damped_l2_norm(self.svd_w.transform(w_chk)[:, :attn_dim], eps)
        chk_vs_jd = (w_chk @ w12_jc.T).toarray().astype(np.float32)

        cv_max = np.zeros((len(uniq_resumes_norm), len(uniq_jds_norm)), dtype=np.float32)
        cv_top3 = np.zeros((len(uniq_resumes_norm), len(uniq_jds_norm)), dtype=np.float32)
        for ri, (start, end) in enumerate(slices):
            blk = chk_vs_jd[start:end]
            cv_max[ri] = blk.max(axis=0)
            cv_top3[ri] = blk.mean(axis=0) if blk.shape[0] <= 3 else np.partition(blk, -3, axis=0)[-3:].mean(axis=0)

        idf11 = self.w11.idf_.astype(np.float32)
        cv_bin11 = (w11_r > 0).astype(np.float32)
        jd_idf11 = (w11_j > 0).astype(np.float32).multiply(idf11)
        denom = np.maximum(np.asarray(jd_idf11.sum(axis=1)).ravel(), 1e-8)
        idf_rec = ((cv_bin11 @ jd_idf11.T).toarray() / denom[None, :]).astype(np.float32)

        r_lens = np.array([max(1, len(r.split())) for r in uniq_resumes_norm], dtype=np.float32)
        dl_norm = 1.0 - 0.75 + 0.75 * (r_lens / max(self.avg_cv_len, 1.0))
        row_scale = (2.5 / (1.0 + 1.5 * dl_norm)).astype(np.float32)
        bm25_norm = (((sparse.diags(row_scale) @ w11_r) @ jd_idf11.T).toarray() / denom[None, :]).astype(np.float32)

        top10_wrec, top25_wrec = self._topk_jd_recall(w11_j, cv_bin11)
        return {
            "cos12": np.clip((w12_r @ w12_j.T).toarray(), 0.0, 1.0).astype(np.float32),
            "cos_core": np.clip((w12_r @ w12_jc.T).toarray(), 0.0, 1.0).astype(np.float32),
            "cos_c4": np.clip((c4_r @ c4_j.T).toarray(), 0.0, 1.0).astype(np.float32),
            "sw_r": sw_r, "sw_j": sw_j, "sw_jc": sw_jc, "sc_r": sc_r, "sc_j": sc_j,
            "s_chk": s_chk, "chk_vs_jd": chk_vs_jd, "slices": slices,
            "cv_max": cv_max, "cv_top3": cv_top3,
            "idf_rec": idf_rec, "bm25_norm": bm25_norm,
            "top10_wrec": top10_wrec, "top25_wrec": top25_wrec,
        }

    @staticmethod
    def _topk_jd_recall(w11_j: sparse.csr_matrix, cv_bin11: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
        n_j, n_v = w11_j.shape
        r10, c10, v10, r25, c25, v25 = [], [], [], [], [], []
        for j in range(n_j):
            row = w11_j.getrow(j)
            if row.nnz == 0:
                continue
            order = np.argsort(-row.data)
            for k, rs, cs, vs in ((10, r10, c10, v10), (25, r25, c25, v25)):
                top = order[:k]
                cols, dat = row.indices[top], row.data[top]
                rs.extend([j] * len(cols))
                cs.extend(cols.tolist())
                vs.extend((dat / max(float(dat.sum()), 1e-8)).tolist())
        m10 = sparse.csr_matrix((v10, (r10, c10)), shape=(n_j, n_v), dtype=np.float32)
        m25 = sparse.csr_matrix((v25, (r25, c25)), shape=(n_j, n_v), dtype=np.float32)
        return (cv_bin11 @ m10.T).toarray().astype(np.float32), (cv_bin11 @ m25.T).toarray().astype(np.float32)

    def assemble_pairs(
        self,
        cache: dict[str, Any],
        r_idx: np.ndarray,
        j_idx: np.ndarray,
        struct_all: np.ndarray,
        indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build (20-scalar matrix, full gated multi-view interaction matrix) for selected pair indices."""
        ri, ji = r_idx[indices], j_idx[indices]
        n = len(indices)
        sw_r, sw_j = cache["sw_r"][ri], cache["sw_j"][ji]
        attn_dim = getattr(self, "attn_dim", min(48, sw_r.shape[1]))
        sw_jc = damped_l2_norm(cache["sw_jc"][ji, :attn_dim], self.svd_damping_eps)
        sc_r, sc_j = cache["sc_r"][ri], cache["sc_j"][ji]

        s_chk, chk_vs_jd, slices = cache["s_chk"], cache["chk_vs_jd"], cache["slices"]
        sw_attn = np.zeros((n, attn_dim), dtype=np.float32)
        for k in range(n):
            start, end = slices[ri[k]]
            scores = chk_vs_jd[start:end, ji[k]]
            weights = np.exp((scores - scores.max()) * 20.0)
            weights /= weights.sum() + 1e-12
            sw_attn[k] = weights @ s_chk[start:end]
        sw_attn = damped_l2_norm(sw_attn, self.svd_damping_eps)

        cos12 = cache["cos12"][ri, ji]
        cos_c4 = cache["cos_c4"][ri, ji]
        idf_rec = cache["idf_rec"][ri, ji]
        scalars = np.column_stack([
            cos12,
            cache["cos_core"][ri, ji],
            cos_c4,
            np.sum(sw_r[:, :32] * sw_j[:, :32], axis=1),
            np.sum(sw_r * sw_j, axis=1),
            np.sum(sc_r * sc_j, axis=1),
            np.sum(sw_attn * sw_jc, axis=1),
            cache["cv_max"][ri, ji],
            cache["cv_top3"][ri, ji],
            idf_rec,
            cache["bm25_norm"][ri, ji],
            cache["top10_wrec"][ri, ji],
            cache["top25_wrec"][ri, ji],
            struct_all[indices],
        ]).astype(np.float32)

        # Gate experience, seniority, and directional SVD differences by domain overlap strength.
        gate = np.clip((cos12 + cos_c4 * 0.5 + idf_rec * 0.5) * 4.0, 0.0, 1.0).astype(np.float32)
        scalars[:, 14] *= gate
        scalars[:, 15] *= gate
        scalars[:, 16] *= gate

        gate_col = gate[:, None]
        full = np.hstack([
            scalars,
            sw_r * sw_j, np.abs(sw_r - sw_j),
            sc_r * sc_j, np.abs(sc_r - sc_j),
            sw_attn * sw_jc, np.abs(sw_attn - sw_jc),
            (sw_r - sw_j) * gate_col,
            (sc_r - sc_j) * gate_col,
            (sw_attn - sw_jc) * gate_col,
        ]).astype(np.float32)
        return scalars, full

    def transform_single(
        self, cv_text: str, jd_text: str, *, taxonomy_path: str | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract (1, 20) scalar and (1, D) full pairwise features for one (CV, JD) pair."""
        cv_norm = normalize_text(cv_text)
        jd_norm = normalize_text(jd_text)
        jd_core = extract_jd_core(jd_norm)
        zero = np.array([0], dtype=np.int32)
        struct = compute_structured_matrix([cv_norm], [jd_norm], zero, zero, taxonomy_path)
        cache = self.precompute_unique([cv_norm], [jd_norm], [jd_core])
        return self.assemble_pairs(cache, zero, zero, struct, zero)


def logit(probs: np.ndarray) -> np.ndarray:
    """Convert probabilities to clipped log-odds for calibrated stacking."""
    clipped = np.clip(probs, 1e-5, 1.0 - 1e-5)
    return np.log(clipped / (1.0 - clipped))


def score_bundle(bundle: dict[str, Any], scalars: np.ndarray, full: np.ndarray) -> np.ndarray:
    """Run calibrated probability inference from a serialized Job Fit bundle and feature matrices."""
    scaled = bounded_scale(
        bundle["scaler"],
        full,
        z_clip_scale=float(bundle.get("z_clip_scale", 3.5)),
        scalar_boost=float(bundle.get("scalar_boost", 1.8)),
    )
    mlp_prob = np.mean([model.predict_proba(scaled)[:, 1] for model in bundle["mlps"]], axis=0)
    hgb_prob = bundle["hgb"].predict_proba(scalars)[:, 1]
    meta = np.column_stack([logit(mlp_prob), logit(hgb_prob)])
    return bundle["calibrator"].predict_proba(meta)[:, 1]
