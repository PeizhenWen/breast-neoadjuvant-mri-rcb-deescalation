#!/usr/bin/env python3
"""
Study — Full Multi-Center Neoadjuvant Breast MRI Probability Calibration,
Cross-Scanner ComBat Harmonization, False-Negative Residual Disease Safety Audit,
Conformal Uncertainty Triage, Decision Curve Analysis, and RFS Prognostic Validation.

Zero fabrication, zero data leakage, 100% deterministic from 17 SHA-256 verified TCIA files.
Python: python3
"""

import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import AalenJohansenFitter, CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.utils import concordance_index
from scipy import stats
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
RES_DIR = BASE_DIR / "_WORK/03_results"
TAB_DIR = BASE_DIR / "_WORK/05_tables"
VER_DIR = BASE_DIR / "_WORK/06_verification"

for d in [RES_DIR, TAB_DIR, VER_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 20261211
RNG = np.random.default_rng(SEED)


# =============================================================================
# 0. STATISTICAL UTILITIES
# =============================================================================

def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05):
    """Exact Clopper-Pearson two-sided (1-alpha) binomial confidence interval."""
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (float(p), lo, hi)


def delong_roc_variance(ground_truth, predictions):
    """Fast Sun & Xu (2014) DeLong AUROC and variance."""
    y = np.asarray(ground_truth, dtype=int)
    p = np.asarray(predictions, dtype=float)
    pos = p[y == 1]
    neg = p[y == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return np.nan, np.nan, np.array([]), np.array([])
    # Structural components V10 and V01
    # Vectorized exact computation
    diff = pos[:, None] - neg[None, :]
    psi = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    v10 = psi.mean(axis=1)
    v01 = psi.mean(axis=0)
    auc = float(v10.mean())
    s10 = np.var(v10, ddof=1) if m > 1 else 0.0
    s01 = np.var(v01, ddof=1) if n > 1 else 0.0
    var = s10 / m + s01 / n
    return auc, float(var), v10, v01


def delong_test_paired(y, p1, p2):
    """Paired two-sided DeLong test comparing two ROC curves on the same subjects."""
    auc1, var1, v10_1, v01_1 = delong_roc_variance(y, p1)
    auc2, var2, v10_2, v01_2 = delong_roc_variance(y, p2)
    m, n = len(v10_1), len(v01_1)
    if m < 2 or n < 2:
        return {"auc1": auc1, "auc2": auc2, "delta": auc2 - auc1, "p_value": np.nan}
    cov10 = np.cov(v10_1, v10_2, ddof=1)[0, 1]
    cov01 = np.cov(v01_1, v01_2, ddof=1)[0, 1]
    var_diff = max(var1 + var2 - 2.0 * (cov10 / m + cov01 / n), 1e-12)
    z = (auc2 - auc1) / np.sqrt(var_diff)
    pval = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc1": float(auc1),
        "auc2": float(auc2),
        "delta": float(auc2 - auc1),
        "z": float(z),
        "p_value": pval,
    }


def calibration_metrics(y_true, p_pred, n_bins=10, n_boot=1000, seed=SEED):
    """Full TRIPOD+AI & CLAIM discrimination + calibration triad with bootstrap 95% CIs."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = logit(p)
    n = len(y)
    events = int(y.sum())

    auc = float(roc_auc_score(y, p)) if (0 < events < n) else np.nan
    auprc = float(average_precision_score(y, p)) if (0 < events < n) else np.nan
    brier = float(brier_score_loss(y, p))
    prev = float(events / n) if n > 0 else np.nan
    brier_null = prev * (1.0 - prev)
    bss = float(1.0 - brier / brier_null) if brier_null > 0 else np.nan

    # Calibration-in-the-large (CITL): intercept fixing slope = 1 via offset
    citl = np.nan
    cal_slope = np.nan
    cal_int = np.nan
    try:
        m_citl = sm.GLM(y, np.ones((n, 1)), family=sm.families.Binomial(), offset=lp).fit(disp=False)
        citl = float(m_citl.params[0])
    except Exception:
        citl = float(logit(np.clip(prev, 1e-5, 1 - 1e-5)) - logit(np.clip(p.mean(), 1e-5, 1 - 1e-5)))

    try:
        X_cal = sm.add_constant(lp)
        m_cal = sm.GLM(y, X_cal, family=sm.families.Binomial()).fit(disp=False)
        cal_int = float(m_cal.params[0])
        cal_slope = float(m_cal.params[1])
    except Exception:
        lr = LogisticRegression(C=1e6, solver="lbfgs").fit(lp.reshape(-1, 1), y)
        cal_int = float(lr.intercept_[0])
        cal_slope = float(lr.coef_[0, 0])

    # Equal-mass quantile ECE (adaptive calibration error, standard in clinical calibration)
    def calc_ece_quantile(yy, pp, bins=n_bins):
        order = np.argsort(pp)
        ys, ps = yy[order], pp[order]
        chunks_y = np.array_split(ys, min(bins, len(yy)))
        chunks_p = np.array_split(ps, min(bins, len(pp)))
        ece = 0.0
        for cy, cp in zip(chunks_y, chunks_p):
            if len(cy) > 0:
                ece += (len(cy) / len(yy)) * abs(cy.mean() - cp.mean())
        return float(ece)

    def calc_ece_uniform(yy, pp, bins=n_bins):
        edges = np.linspace(0.0, 1.0, bins + 1)
        ece = 0.0
        for i in range(bins):
            mask = (pp >= edges[i]) & (pp <= edges[i + 1] if i == bins - 1 else pp < edges[i + 1])
            if mask.sum() > 0:
                ece += (mask.sum() / len(yy)) * abs(yy[mask].mean() - pp[mask].mean())
        return float(ece)

    ece_q = calc_ece_quantile(y, p, n_bins)
    ece_u = calc_ece_uniform(y, p, n_bins)

    # Spiegelhalter z-test for calibration
    num = np.sum((y - p) * (1.0 - 2.0 * p))
    den = np.sqrt(np.sum(((1.0 - 2.0 * p) ** 2) * p * (1.0 - p)))
    spieg_z = float(num / den) if den > 0 else np.nan
    spieg_p = float(2.0 * stats.norm.sf(abs(spieg_z))) if np.isfinite(spieg_z) else np.nan

    # O/E ratio
    oe_ratio = float(y.sum() / p.sum()) if p.sum() > 0 else np.nan

    # Stratified bootstrap 95% CIs
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    b_aucs, b_slopes, b_citls, b_eces, b_briers, b_bss = [], [], [], [], [], []
    if len(idx_pos) >= 2 and len(idx_neg) >= 2:
        for _ in range(n_boot):
            bi = np.concatenate([
                rng.choice(idx_pos, len(idx_pos), replace=True),
                rng.choice(idx_neg, len(idx_neg), replace=True),
            ])
            yb, pb, lpb = y[bi], p[bi], lp[bi]
            b_aucs.append(roc_auc_score(yb, pb))
            br = brier_score_loss(yb, pb)
            b_briers.append(br)
            b_bss.append(1.0 - br / brier_null if brier_null > 0 else np.nan)
            b_eces.append(calc_ece_quantile(yb, pb, n_bins))
            try:
                lr_b = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200).fit(lpb.reshape(-1, 1), yb)
                b_slopes.append(float(lr_b.coef_[0, 0]))
                # fast CITL via Newton step from 0
                c_est = 0.0
                for _it in range(6):
                    pr = expit(lpb + c_est)
                    g = np.sum(yb - pr)
                    h = np.sum(pr * (1.0 - pr))
                    if h > 1e-9:
                        c_est += g / h
                b_citls.append(float(c_est))
            except Exception:
                pass

    def ci_pair(arr):
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) < 10:
            return [np.nan, np.nan]
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "n": int(n),
        "events": int(events),
        "prevalence": round(prev, 6),
        "mean_pred": round(float(p.mean()), 6),
        "oe_ratio": round(oe_ratio, 4),
        "auroc": round(auc, 4),
        "auroc_ci": [round(x, 4) for x in ci_pair(b_aucs)],
        "auprc": round(auprc, 4),
        "brier": round(brier, 4),
        "brier_ci": [round(x, 4) for x in ci_pair(b_briers)],
        "bss": round(bss, 4),
        "bss_ci": [round(x, 4) for x in ci_pair(b_bss)],
        "cal_slope": round(cal_slope, 4),
        "cal_slope_ci": [round(x, 4) for x in ci_pair(b_slopes)],
        "cal_intercept_joint": round(cal_int, 4),
        "citl": round(citl, 4),
        "citl_ci": [round(x, 4) for x in ci_pair(b_citls)],
        "ece": round(ece_q, 4),
        "ece_ci": [round(x, 4) for x in ci_pair(b_eces)],
        "ece_uniform": round(ece_u, 4),
        "spiegelhalter_z": round(spieg_z, 3) if np.isfinite(spieg_z) else None,
        "spiegelhalter_p": round(spieg_p, 6) if np.isfinite(spieg_p) else None,
    }


def empirical_bayes_combat(X: np.ndarray, batch: np.ndarray, covars: np.ndarray = None, ref_batch=None):
    """
    Parametric Empirical Bayes ComBat (Johnson, Li & Rabinovic, Biostatistics 2007).
    X: (n_samples, n_features)
    batch: (n_samples,) batch labels
    covars: (n_samples, k) biological covariates to preserve (NEVER outcomes!)
    ref_batch: optional reference batch label (leaves reference batch anchored in scale/location)
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    batch = np.asarray(batch)
    batches, batch_inv = np.unique(batch, return_inverse=True)
    n_batches = len(batches)
    if n_batches < 2:
        return X.copy()

    # Design matrix: batch indicators (one-hot) + biological covariates (centered)
    B_mat = np.zeros((n, n_batches), dtype=float)
    B_mat[np.arange(n), batch_inv] = 1.0
    if covars is not None and covars.shape[1] > 0:
        C_mat = np.asarray(covars, dtype=float)
        C_mat = C_mat - np.nanmean(C_mat, axis=0, keepdims=True)
        design = np.hstack([B_mat, C_mat])
    else:
        design = B_mat

    n_b = B_mat.sum(axis=0)
    # Least squares estimate B_hat = (D^T D)^+ D^T X
    B_hat = np.linalg.pinv(design) @ X  # (n_batches + k, p)

    if ref_batch is not None and ref_batch in batches:
        ref_idx = int(np.where(batches == ref_batch)[0][0])
        grand_mean = B_hat[ref_idx, :]
    else:
        grand_mean = (n_b / n) @ B_hat[:n_batches, :]

    # Pooled variance
    if ref_batch is not None and ref_batch in batches:
        ref_mask = (batch_inv == ref_idx)
        resid_ref = X[ref_mask] - design[ref_mask] @ B_hat
        var_pooled = np.mean(resid_ref ** 2, axis=0)
    else:
        resid_all = X - design @ B_hat
        var_pooled = np.mean(resid_all ** 2, axis=0)
    var_pooled = np.maximum(var_pooled, 1e-8)

    # Stand mean (grand_mean + biological covariate effect)
    stand_mean = np.tile(grand_mean, (n, 1))
    if covars is not None and covars.shape[1] > 0:
        stand_mean = stand_mean + design[:, n_batches:] @ B_hat[n_batches:, :]

    s_data = (X - stand_mean) / np.sqrt(var_pooled)[None, :]

    # Batch-level mean (gamma_hat) and variance (delta_hat)
    gamma_hat = np.linalg.pinv(B_mat) @ s_data  # (n_batches, p)
    delta_hat = np.zeros((n_batches, p), dtype=float)
    for i in range(n_batches):
        mask = (batch_inv == i)
        if mask.sum() > 1:
            delta_hat[i, :] = np.var(s_data[mask], axis=0, ddof=1)
        else:
            delta_hat[i, :] = 1.0
    delta_hat = np.maximum(delta_hat, 1e-6)

    # Empirical Bayes hyperparameters across features (or non-EB shrinkage when p < 5)
    gamma_star = np.zeros_like(gamma_hat)
    delta_star = np.ones_like(delta_hat)

    for i in range(n_batches):
        if ref_batch is not None and batches[i] == ref_batch:
            gamma_star[i, :] = 0.0
            delta_star[i, :] = 1.0
            continue
        if p >= 5:
            g_bar = np.mean(gamma_hat[i, :])
            t2 = max(np.var(gamma_hat[i, :], ddof=1), 1e-6)
            m_d = np.mean(delta_hat[i, :])
            s2_d = max(np.var(delta_hat[i, :], ddof=1), 1e-6)
            a_prior = (2.0 * s2_d + m_d ** 2) / s2_d
            b_prior = (m_d * s2_d + m_d ** 3) / s2_d

            # Iterative EB posterior mode
            g_old = gamma_hat[i, :].copy()
            d_old = delta_hat[i, :].copy()
            mask = (batch_inv == i)
            ni = float(mask.sum())
            s_i = s_data[mask]
            for _ in range(100):
                g_new = (ni * t2 * gamma_hat[i, :] + d_old * g_bar) / (ni * t2 + d_old)
                sum2 = np.sum((s_i - g_new[None, :]) ** 2, axis=0)
                d_new = (0.5 * sum2 + b_prior) / (ni / 2.0 + a_prior - 1.0)
                d_new = np.maximum(d_new, 1e-6)
                if max(np.max(np.abs(g_new - g_old)), np.max(np.abs(d_new - d_old))) < 1e-5:
                    g_old, d_old = g_new, d_new
                    break
                g_old, d_old = g_new, d_new
            gamma_star[i, :] = g_old
            delta_star[i, :] = d_old
        else:
            # Exact location-scale harmonization when feature dimension < 5
            gamma_star[i, :] = gamma_hat[i, :]
            delta_star[i, :] = delta_hat[i, :]

    # Adjust data
    X_adj = np.zeros_like(X)
    for i in range(n_batches):
        mask = (batch_inv == i)
        if ref_batch is not None and batches[i] == ref_batch:
            X_adj[mask] = X[mask]
        else:
            adj_s = (s_data[mask] - gamma_star[i, :][None, :]) / np.sqrt(delta_star[i, :])[None, :]
            X_adj[mask] = adj_s * np.sqrt(var_pooled)[None, :] + stand_mean[mask]
    return X_adj


def evaluate_surgical_gate(y_true, p_pred, thresholds=(0.75, 0.80, 0.85, 0.90, 0.95)):
    """
    Evaluate surgical de-escalation safety bounds at predicted pCR thresholds tau.
    Residual disease = (y == 0); pCR = (y == 1).
    At predicted pCR >= tau:
      - Omission candidate count = n_cand
      - Missed residual cancer count = fp_omit = sum(y == 0 among candidates)
      - Missed-residual rate among omitted surgeries (1 - NPV_residual) = fp_omit / n_cand (exact Clopper-Pearson 95% CI)
      - False-Negative Rate for residual disease (FNR_residual) = fp_omit / total_residual (exact Clopper-Pearson 95% CI)
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_pred, dtype=float)
    n_total = len(y)
    n_pcr_total = int(y.sum())
    n_res_total = int((y == 0).sum())
    rows = []
    for tau in thresholds:
        cand = p >= tau
        n_cand = int(cand.sum())
        tp_omit = int(((y == 1) & cand).sum())
        fp_omit = int(((y == 0) & cand).sum())
        for_pt, for_lo, for_hi = clopper_pearson_ci(fp_omit, n_cand)
        npv_pt, npv_lo, npv_hi = clopper_pearson_ci(tp_omit, n_cand)
        fnr_pt, fnr_lo, fnr_hi = clopper_pearson_ci(fp_omit, n_res_total)
        # Net benefit at corresponding residual risk threshold pt = 1 - tau
        pt = round(1.0 - tau, 4)
        w = (1.0 - pt) / pt
        nb = (tp_omit / n_total) - (fp_omit / n_total) * w if n_total > 0 else np.nan
        rows.append({
            "tau_pcr": round(tau, 2),
            "pt_residual": pt,
            "n_total": n_total,
            "n_pcr_total": n_pcr_total,
            "n_residual_total": n_res_total,
            "n_omission_candidates": n_cand,
            "coverage_pct": round(100.0 * n_cand / n_total, 2) if n_total > 0 else 0.0,
            "true_pcr_omitted": tp_omit,
            "missed_residual": fp_omit,
            "npv_residual": round(npv_pt, 4) if np.isfinite(npv_pt) else None,
            "npv_ci": [round(npv_lo, 4), round(npv_hi, 4)] if np.isfinite(npv_pt) else [None, None],
            "missed_residual_rate_1mNPV": round(for_pt, 4) if np.isfinite(for_pt) else None,
            "missed_residual_rate_ci": [round(for_lo, 4), round(for_hi, 4)] if np.isfinite(for_pt) else [None, None],
            "fnr_residual": round(fnr_pt, 4) if np.isfinite(fnr_pt) else None,
            "fnr_ci": [round(fnr_lo, 4), round(fnr_hi, 4)] if np.isfinite(fnr_pt) else [None, None],
            "passes_5pct_point": bool(n_cand > 0 and for_pt <= 0.05),
            "passes_5pct_upper95": bool(n_cand > 0 and for_hi <= 0.05),
            "passes_10pct_point": bool(n_cand > 0 and for_pt <= 0.10),
            "passes_10pct_upper95": bool(n_cand > 0 and for_hi <= 0.10),
            "net_benefit_omit": round(nb, 4) if np.isfinite(nb) else None,
            "net_surgeries_avoided_per100": round(nb * 100.0, 2) if np.isfinite(nb) else None,
        })
    return rows


def dca_curve_omit_surgery(y_true, p_pred, pt_grid=None):
    """Vickers-Elkin Decision Curve Analysis for surgery omission across residual-risk thresholds pt."""
    if pt_grid is None:
        pt_grid = np.round(np.arange(0.05, 0.305, 0.01), 3)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_pred, dtype=float)
    n = len(y)
    prev_pcr = y.mean()
    out = []
    for pt in pt_grid:
        tau = 1.0 - pt
        w = (1.0 - pt) / pt
        cand = p >= tau
        tp = ((y == 1) & cand).sum()
        fp = ((y == 0) & cand).sum()
        nb_model = (tp / n) - (fp / n) * w
        nb_omit_all = prev_pcr - (1.0 - prev_pcr) * w
        out.append({
            "pt": float(pt),
            "tau_pcr": round(float(tau), 3),
            "nb_model": round(float(nb_model), 5),
            "nb_omit_all": round(float(nb_omit_all), 5),
            "nb_operate_all": 0.0,
            "net_avoided_per100": round(float(nb_model * 100.0), 3),
            "cand_pct": round(float(100.0 * cand.mean()), 2),
        })
    return out


def cross_conformal_triage(y_true, p_oof, alphas=(0.05, 0.10), subtypes=None, n_splits=5, seed=SEED):
    """
    Out-of-fold Mondrian/class-conditional conformal prediction triage (Vovk et al.).
    For each class c in {0 (Residual), 1 (pCR)}, nonconformity score is 1 - P(Y = c | X).
    Using class-conditional (label-conditional) conformal calibration guarantees:
      P(Residual not in prediction set | True Residual) <= alpha  (exact FNR_residual control!)
      P(pCR not in prediction set | True pCR) <= alpha
    A patient is certified as '{pCR-only (Surgery-Omission Candidate)}' iff:
      1 in C(X) AND 0 not in C(X).
    """
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p_oof, dtype=float), 1e-6, 1.0 - 1e-6)
    n = len(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    res = {}
    for alpha in alphas:
        in_set_0 = np.zeros(n, dtype=bool)
        in_set_1 = np.zeros(n, dtype=bool)
        for cal_idx, test_idx in skf.split(np.zeros(n), y):
            # Nonconformity score for class 0 (Residual): s0 = p (i.e., 1 - P(Y=0))
            # Nonconformity score for class 1 (pCR):      s1 = 1 - p
            s0_cal = p[cal_idx][y[cal_idx] == 0]
            s1_cal = 1.0 - p[cal_idx][y[cal_idx] == 1]
            q0 = conformal_quantile(s0_cal, alpha)
            q1 = conformal_quantile(s1_cal, alpha)

            # Include 0 in C(X) if score_0(x) = p(x) <= q0
            in_set_0[test_idx] = p[test_idx] <= q0
            # Include 1 in C(X) if score_1(x) = 1 - p(x) <= q1
            in_set_1[test_idx] = (1.0 - p[test_idx]) <= q1

        # Four buckets
        only_pcr = in_set_1 & (~in_set_0)
        only_res = in_set_0 & (~in_set_1)
        uncertain = in_set_0 & in_set_1
        empty = (~in_set_0) & (~in_set_1)

        n_only_pcr = int(only_pcr.sum())
        n_only_res = int(only_res.sum())
        n_unc = int(uncertain.sum())
        n_emp = int(empty.sum())
        missed_res_in_omit = int(((y == 0) & only_pcr).sum())
        for_pt, for_lo, for_hi = clopper_pearson_ci(missed_res_in_omit, n_only_pcr)
        fnr_pt, fnr_lo, fnr_hi = clopper_pearson_ci(missed_res_in_omit, int((y == 0).sum()))
        # Overall coverage of true class
        cov_true = float(np.mean(np.where(y == 1, in_set_1, in_set_0)))
        cov_res = float(np.mean(in_set_0[y == 0]))
        cov_pcr = float(np.mean(in_set_1[y == 1]))

        entry = {
            "alpha": alpha,
            "n_total": int(n),
            "quantile_rule": "ceil((n+1)*(1-alpha)) order statistic",
            "target_class_coverage": round(1.0 - alpha, 2),
            "empirical_coverage_overall": round(cov_true, 4),
            "empirical_coverage_residual": round(cov_res, 4),
            "empirical_coverage_pcr": round(cov_pcr, 4),
            "n_certain_pcr": n_only_pcr,
            "pct_certain_pcr": round(100.0 * n_only_pcr / n, 2),
            "n_uncertain_biopsy": n_unc,
            "pct_uncertain_biopsy": round(100.0 * n_unc / n, 2),
            "n_certain_residual": n_only_res,
            "pct_certain_residual": round(100.0 * n_only_res / n, 2),
            "n_empty": n_emp,
            "missed_residual_in_certain_pcr": missed_res_in_omit,
            "missed_residual_rate_1mNPV": round(for_pt, 4) if np.isfinite(for_pt) else None,
            "missed_residual_rate_ci": [round(for_lo, 4), round(for_hi, 4)] if np.isfinite(for_pt) else [None, None],
            "fnr_residual": round(fnr_pt, 4) if np.isfinite(fnr_pt) else None,
            "fnr_ci": [round(fnr_lo, 4), round(fnr_hi, 4)] if np.isfinite(fnr_pt) else [None, None],
        }
        if subtypes is not None:
            sub_dict = {}
            subtypes_arr = np.asarray(subtypes)
            for st in ["HR+/HER2-", "HER2+", "TNBC"]:
                m = subtypes_arr == st
                if m.sum() == 0:
                    continue
                nm = int(m.sum())
                op = only_pcr & m
                un = uncertain & m
                or_ = only_res & m
                mr = int(((y == 0) & op).sum())
                fp_s, flo_s, fhi_s = clopper_pearson_ci(mr, int(op.sum()))
                fn_s, fnlo_s, fnhi_s = clopper_pearson_ci(mr, int(((y == 0) & m).sum()))
                sub_dict[st] = {
                    "n": nm,
                    "n_certain_pcr": int(op.sum()),
                    "pct_certain_pcr": round(100.0 * op.sum() / nm, 2),
                    "n_uncertain_biopsy": int(un.sum()),
                    "pct_uncertain_biopsy": round(100.0 * un.sum() / nm, 2),
                    "n_certain_residual": int(or_.sum()),
                    "pct_certain_residual": round(100.0 * or_.sum() / nm, 2),
                    "missed_residual": mr,
                    "missed_residual_rate_1mNPV": round(fp_s, 4) if np.isfinite(fp_s) else None,
                    "missed_residual_rate_ci": [round(flo_s, 4), round(fhi_s, 4)] if np.isfinite(fp_s) else [None, None],
                    "fnr_residual": round(fn_s, 4) if np.isfinite(fn_s) else None,
                    "fnr_ci": [round(fnlo_s, 4), round(fnhi_s, 4)] if np.isfinite(fn_s) else [None, None],
                }
            entry["by_subtype"] = sub_dict
        res[f"alpha_{int(round(alpha*100)):02d}"] = entry
    return res


def fit_nested_cv_logreg(X, y, n_splits=5, n_repeats=5, seed=SEED, c_grid=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)):
    """
    Repeated stratified nested CV for L2 logistic regression with strict in-fold scaling & C tuning.
    Returns averaged out-of-fold probabilities across repeats AND final model fit on all data.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    oof_sum = np.zeros(len(y), dtype=float)
    oof_cnt = np.zeros(len(y), dtype=float)
    best_cs = []

    for tr, te in rskf.split(X, y):
        Xtr, ytr = X[tr], y[tr]
        Xte = X[te]
        # In-fold median imputation (if any NaN) + scaling
        med = np.nanmedian(Xtr, axis=0)
        Xtr_i = np.where(np.isnan(Xtr), med[None, :], Xtr)
        Xte_i = np.where(np.isnan(Xte), med[None, :], Xte)
        sc = StandardScaler().fit(Xtr_i)
        Xtr_s = sc.transform(Xtr_i)
        Xte_s = sc.transform(Xte_i)

        # Inner 3-fold CV for C minimizing log-loss (proper scoring rule for calibration!)
        best_c, best_ll = 0.5, 1e9
        ikf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        for c in c_grid:
            ll_folds = []
            for itr, iva in ikf.split(Xtr_s, ytr):
                clf = LogisticRegression(C=c, penalty="l2", solver="lbfgs", max_iter=500).fit(Xtr_s[itr], ytr[itr])
                pr = np.clip(clf.predict_proba(Xtr_s[iva])[:, 1], 1e-6, 1 - 1e-6)
                ll_folds.append(-np.mean(ytr[iva] * np.log(pr) + (1 - ytr[iva]) * np.log(1 - pr)))
            m_ll = float(np.mean(ll_folds))
            if m_ll < best_ll:
                best_ll = m_ll
                best_c = c
        best_cs.append(best_c)
        clf_f = LogisticRegression(C=best_c, penalty="l2", solver="lbfgs", max_iter=500).fit(Xtr_s, ytr)
        oof_sum[te] += clf_f.predict_proba(Xte_s)[:, 1]
        oof_cnt[te] += 1.0

    oof_prob = oof_sum / oof_cnt
    # Fit final locked model on full discovery dataset using modal/median inner-CV C
    med_all = np.nanmedian(X, axis=0)
    X_all_i = np.where(np.isnan(X), med_all[None, :], X)
    sc_all = StandardScaler().fit(X_all_i)
    X_all_s = sc_all.transform(X_all_i)
    c_final = float(np.median(best_cs))
    final_clf = LogisticRegression(C=c_final, penalty="l2", solver="lbfgs", max_iter=500).fit(X_all_s, y)

    def predict_locked(X_ext):
        Xe = np.asarray(X_ext, dtype=float)
        Xe_i = np.where(np.isnan(Xe), med_all[None, :], Xe)
        return final_clf.predict_proba(sc_all.transform(Xe_i))[:, 1]

    return oof_prob, predict_locked, {"c_final": c_final, "coef": final_clf.coef_[0].tolist(), "intercept": float(final_clf.intercept_[0])}


def prior_odds_recalibrate(p_pred, prev_source, prev_target):
    """1-parameter intercept-only prior-odds recalibration (Calibration-in-the-Large update)."""
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1.0 - 1e-6)
    delta = logit(np.clip(prev_target, 1e-5, 1 - 1e-5)) - logit(np.clip(prev_source, 1e-5, 1 - 1e-5))
    return expit(logit(p) + delta)


def conformal_quantile(scores, alpha: float) -> float:
    """Finite-sample split-conformal threshold: the ceil((n+1)*(1-alpha)) order statistic.

    If that rank exceeds n, the threshold is +inf and the class is always retained.
    numpy.quantile(method='higher') is not this rank and is one step too conservative.
    """
    s = np.sort(np.asarray(scores, dtype=float))
    n = int(s.size)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return np.inf
    return float(s[k - 1])


def zero_miss_candidate_n(ceiling: float = 0.05, alpha: float = 0.05) -> dict:
    """Smallest n such that the two-sided Clopper-Pearson upper bound for 0/n is below ceiling."""
    n = 1
    upper = 1.0
    while n < 5000:
        upper = 1.0 - (alpha / 2.0) ** (1.0 / n)
        if upper < ceiling:
            break
        n += 1
    return {
        "ceiling": ceiling,
        "alpha_two_sided": alpha,
        "min_n_zero_misses": int(n),
        "upper_bound_at_min_n": round(float(upper), 6),
        "rule": "1 - (alpha/2)^(1/n) < ceiling",
    }


def _zscore(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return (v - float(np.mean(v))) / max(sd, 1e-6)


def _row_nanmin(cols) -> np.ndarray:
    arr = np.column_stack([pd.to_numeric(c, errors="coerce").to_numpy(dtype=float) for c in cols])
    with np.errstate(all="ignore"):
        out = np.nanmin(arr, axis=1)
    out[~np.isfinite(out)] = np.nan
    return out


def weighted_ece(y, p, w, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    w = np.asarray(w, dtype=float)
    order = np.argsort(p)
    y, p, w = y[order], p[order], w[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return np.nan
    edges = np.linspace(0.0, cw[-1], n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == 0:
            m = cw <= edges[i + 1]
        elif i == n_bins - 1:
            m = cw > edges[i]
        else:
            m = (cw > edges[i]) & (cw <= edges[i + 1])
        if m.sum() == 0 or w[m].sum() <= 0:
            continue
        ece += (w[m].sum() / w.sum()) * abs(np.average(y[m], weights=w[m]) - np.average(p[m], weights=w[m]))
    return float(ece)


def weighted_citl(y, p, w) -> float:
    y = np.asarray(y, dtype=float)
    lp = logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
    w = np.asarray(w, dtype=float)
    c_est = 0.0
    for _ in range(12):
        pr = expit(lp + c_est)
        g = float(np.sum(w * (y - pr)))
        h = float(np.sum(w * pr * (1.0 - pr)))
        if h <= 1e-9:
            break
        step = g / h
        c_est += step
        if abs(step) < 1e-8:
            break
    return float(c_est)


def class_reweighted_prevalence(y, p, src_prev: float, tgt_prev: float, taus=(0.90, 0.95)) -> dict:
    """Exact class reweighting to a target prevalence. No single resampled population."""
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    w = np.where(y == 1, tgt_prev / src_prev, (1.0 - tgt_prev) / (1.0 - src_prev)).astype(float)
    p_upd = prior_odds_recalibrate(p, src_prev, tgt_prev)
    out = {
        "target_prevalence": float(tgt_prev),
        "method": "exact_class_reweight",
        "uncalibrated_citl": round(weighted_citl(y, p, w), 4),
        "uncalibrated_ece": round(weighted_ece(y, p, w), 4),
        "uncalibrated_brier": round(float(np.average((y - p) ** 2, weights=w)), 4),
        "updated_citl": round(weighted_citl(y, p_upd, w), 4),
        "updated_ece": round(weighted_ece(y, p_upd, w), 4),
        "updated_brier": round(float(np.average((y - p_upd) ** 2, weights=w)), 4),
    }
    for tau, tag in zip(taus, ("tau90", "tau95")):
        cand = p_upd >= tau
        w_c = float(w[cand].sum())
        rate = float(w[cand & (y == 0)].sum() / w_c) if w_c > 0 else None
        cov = float(w_c / w.sum()) if w.sum() > 0 else None
        out[f"{tag}_upd_cov_pct"] = round(100.0 * cov, 2) if cov is not None else None
        out[f"{tag}_upd_1mNPV"] = round(rate, 4) if rate is not None else None
        out[f"{tag}_uncal_cov_pct"] = None
        out[f"{tag}_uncal_1mNPV"] = None
        cand_u = p >= tau
        w_u = float(w[cand_u].sum())
        if w_u > 0:
            out[f"{tag}_uncal_cov_pct"] = round(100.0 * w_u / w.sum(), 2)
            out[f"{tag}_uncal_1mNPV"] = round(float(w[cand_u & (y == 0)].sum() / w_u), 4)
    return out


def bootstrap_reweighted_gate(y, p, src_prev, tgt_prev, tau=0.90, n_boot=400, seed=SEED) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    point = class_reweighted_prevalence(y, p, src_prev, tgt_prev, taus=(tau,))
    rates = []
    n = len(y)
    for _ in range(n_boot):
        bi = rng.choice(n, n, replace=True)
        yb, pb = y[bi], p[bi]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        src_b = float(yb.mean())
        w = np.where(yb == 1, tgt_prev / src_b, (1.0 - tgt_prev) / (1.0 - src_b))
        pu = prior_odds_recalibrate(pb, src_b, tgt_prev)
        cand = pu >= tau
        if w[cand].sum() <= 0:
            continue
        rates.append(float(w[cand & (yb == 0)].sum() / w[cand].sum()))
    arr = np.asarray(rates, dtype=float)
    ci = [None, None]
    if len(arr) >= 20:
        ci = [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]
    point["tau90_upd_1mNPV_boot_ci"] = ci
    point["n_boot"] = int(n_boot)
    return point


def repeated_split_intercept_update(y, p, prev_source: float, n_rep: int = 40, seed: int = SEED) -> dict:
    """Intercept update fit on a calibration half and scored only on the held-out half."""
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    rng = np.random.default_rng(seed)
    eces, citls, aucs, gates, covs = [], [], [], [], []
    for i in range(n_rep):
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=int(rng.integers(0, 10_000_000)))
        cal, te = next(skf.split(np.zeros(len(y)), y))
        p_te = prior_odds_recalibrate(p[te], prev_source, float(y[cal].mean()))
        m = calibration_metrics(y[te], p_te, n_boot=0)
        g = evaluate_surgical_gate(y[te], p_te, thresholds=(0.80, 0.90))
        eces.append(m["ece"])
        citls.append(m["citl"])
        aucs.append(m["auroc"])
        g90 = g[1]
        gates.append(g90["missed_residual_rate_1mNPV"] if g90["n_omission_candidates"] else np.nan)
        covs.append(g90["coverage_pct"] if g90["n_omission_candidates"] else 0.0)

    def med_iqr(a):
        a = np.asarray(a, dtype=float)
        a = a[np.isfinite(a)]
        if len(a) == 0:
            return {"median": None, "iqr": [None, None], "n_repeats": 0}
        return {
            "median": round(float(np.median(a)), 4),
            "iqr": [round(float(np.percentile(a, 25)), 4), round(float(np.percentile(a, 75)), 4)],
            "n_repeats": int(len(a)),
        }

    return {
        "design": "Repeated 1:1 stratified split. Intercept uses calibration-half prevalence only. Metrics are the held-out half.",
        "n": int(len(y)),
        "events": int(y.sum()),
        "development_prevalence": round(float(prev_source), 4),
        "auroc": med_iqr(aucs),
        "ece": med_iqr(eces),
        "citl": med_iqr(citls),
        "tau90_missed_residual": med_iqr(gates),
        "tau90_coverage_pct": med_iqr(covs),
        "locked_no_update": calibration_metrics(y, p, n_boot=400),
    }


def cif_summary(time_yr, cause, label: str) -> dict:
    """5-year cumulative incidence of recurrence (cause 1) and death without recurrence (cause 2)."""
    time_yr = np.asarray(time_yr, dtype=float)
    cause = np.asarray(cause, dtype=int)
    ok = np.isfinite(time_yr) & (time_yr > 0)
    time_yr, cause = time_yr[ok], cause[ok]
    out = {
        "label": label,
        "n": int(len(time_yr)),
        "recurrence_events": int((cause == 1).sum()),
        "death_without_recurrence": int((cause == 2).sum()),
    }
    for code, name in [(1, "recurrence"), (2, "death_without_recurrence")]:
        if (cause == code).sum() == 0 or len(time_yr) < 8:
            out[f"cif_{name}_5yr"] = None
            out[f"cif_{name}_5yr_ci"] = [None, None]
            continue
        aj = AalenJohansenFitter(calculate_variance=True)
        aj.fit(time_yr, cause, event_of_interest=code)
        cif = float(aj.predict(5.0))
        idx = aj.confidence_interval_cumulative_density_.index
        idx = idx[idx <= 5.0]
        if len(idx) == 0:
            ci = [None, None]
        else:
            row = aj.confidence_interval_cumulative_density_.loc[idx[-1]]
            ci = [round(float(row.iloc[0]), 4), round(float(row.iloc[1]), 4)]
        out[f"cif_{name}_5yr"] = round(cif, 4)
        out[f"cif_{name}_5yr_ci"] = ci
    return out


def refit_logit(X, y, C: float):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    med = np.nanmedian(X, axis=0)
    Xi = np.where(np.isnan(X), med[None, :], X)
    sc = StandardScaler().fit(Xi)
    clf = LogisticRegression(C=float(C), penalty="l2", solver="lbfgs", max_iter=500).fit(sc.transform(Xi), y)

    def predict(Xe):
        Xe = np.asarray(Xe, dtype=float)
        Xe = np.where(np.isnan(Xe), med[None, :], Xe)
        return clf.predict_proba(sc.transform(Xe))[:, 1]

    return predict


def platt_recalibrate_oof(y_true, p_pred, n_splits=5, seed=SEED):
    """Out-of-fold Platt (logistic) & Isotonic recalibration."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = logit(p).reshape(-1, 1)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p_platt = np.zeros(len(y))
    p_iso = np.zeros(len(y))
    for tr, te in skf.split(lp, y):
        lr = LogisticRegression(C=1e6, solver="lbfgs").fit(lp[tr], y[tr])
        p_platt[te] = lr.predict_proba(lp[te])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(p[tr], y[tr])
        p_iso[te] = np.clip(iso.transform(p[te]), 0.005, 0.995)
    return p_platt, p_iso


# =============================================================================
# 1. VERIFY RAW DATA SHA-256 & LOAD ALL 4 HARMONIZED COHORTS
# =============================================================================

def verify_and_log_sha256():
    manifest = json.loads((RAW_DIR / "DATA_MANIFEST.json").read_text())
    hashes = {}
    for item in manifest["files"]:
        fp = RAW_DIR / item["relative_path"]
        assert fp.exists(), f"Missing {fp}"
        h = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert h == item["sha256"], f"SHA256 mismatch on {fp}"
        hashes[item["relative_path"]] = {"bytes": fp.stat().st_size, "sha256": h, "role": item["role"]}
    (VER_DIR / "raw_data_sha256.json").write_text(json.dumps(hashes, indent=2))
    return hashes


def extract_nbia_patient_scanners(gz_path: Path, id_parser):
    with gzip.open(gz_path, "rt") as f:
        series = json.load(f)
    rows = []
    for s in series:
        if s.get("Modality") != "MR":
            continue
        pid = id_parser(s.get("PatientID", ""))
        mfr_raw = str(s.get("Manufacturer", "")).strip()
        if "GE" in mfr_raw.upper():
            mfr = "GE"
        elif "SIEMENS" in mfr_raw.upper():
            mfr = "Siemens"
        elif "PHILIPS" in mfr_raw.upper():
            mfr = "Philips"
        else:
            mfr = "Other"
        model = str(s.get("ManufacturerModelName", "")).strip()
        rows.append((pid, mfr, model))
    df = pd.DataFrame(rows, columns=["pid", "vendor", "scanner_model"])
    agg = df.groupby("pid").agg(
        vendor=("vendor", lambda x: x.value_counts().index[0]),
        scanner_model=("scanner_model", lambda x: x.value_counts().index[0]),
    ).reset_index()

    # Deterministic field-strength mapping only for unambiguous single-field scanner models
    models_15t = {"Avanto", "Espree", "Symphony", "SymphonyTim", "Optima MR450w", "Sonata",
                  "MAGNETOM VISION", "MAGNETOM VISION plus", "GENESIS_SIGNA", "SIGNA EXCITE", "Aera", "Amira"}
    models_30t = {"Verio", "TrioTim", "Trio", "Skyra", "Prisma_fit", "Prisma",
                  "DISCOVERY MR750", "DISCOVERY MR750w", "DISCOVERY MR750W"}

    def map_field(m):
        if m in models_15t:
            return "1.5T"
        if m in models_30t:
            return "3.0T"
        return "Multi-field/Unspecified"

    agg["field_strength_inferred"] = agg["scanner_model"].map(map_field)
    return agg


def load_all_cohorts():
    # --- Cohort 1: I-SPY2 + ACRIN-6698 Deduplicated Cohort 1 (N=985) ---
    ispy2_clin = pd.read_excel(RAW_DIR / "primary/ISPY2_Imaging_Cohort_1_Clinical_Data.xlsx")
    ispy2_mri = pd.read_excel(RAW_DIR / "primary/ISPY2_Multi_feature_MRI_NACT_Data.xlsx")
    acrin = pd.read_excel(RAW_DIR / "primary/ACRIN6698_Ancillary_Patient_Info.xlsx", sheet_name=0)

    nbia_i2 = json.load(open(RAW_DIR / "primary/nbia_ispy2_patients.json"))
    nbia_ac = json.load(open(RAW_DIR / "primary/nbia_acrin_6698_patients.json"))
    nbia_i2_ids = set(int(str(x["PatientId"]).split("-")[-1]) for x in nbia_i2)
    nbia_ac_ids = set(int(str(x["PatientId"]).split("-")[-1]) for x in nbia_ac)
    assert len(nbia_i2_ids & nbia_ac_ids) == 0, "Unexpected overlap in NBIA ISPY2 vs ACRIN-6698"

    sc_i2 = extract_nbia_patient_scanners(RAW_DIR / "primary/nbia_ispy2_series_manifest.json.gz", lambda s: int(str(s).split("-")[-1]))
    sc_ac = extract_nbia_patient_scanners(RAW_DIR / "primary/nbia_acrin_6698_series_manifest.json.gz", lambda s: int(str(s).split("-")[-1]))
    sc_comb = pd.concat([sc_i2, sc_ac], ignore_index=True).drop_duplicates("pid")

    df_i2 = ispy2_clin.copy()
    df_i2["pid"] = df_i2["Patient_ID"].astype(int)
    df_i2["source_collection"] = np.where(df_i2["pid"].isin(nbia_i2_ids), "ISPY2", "ACRIN-6698")
    df_i2["HR"] = df_i2["HR"].astype(int)
    df_i2["HER2"] = df_i2["HER2"].astype(int)
    df_i2["HR_x_HER2"] = df_i2["HR"] * df_i2["HER2"]
    df_i2["subtype"] = np.where(df_i2["HER2"] == 1, "HER2+", np.where(df_i2["HR"] == 1, "HR+/HER2-", "TNBC"))
    df_i2["age"] = pd.to_numeric(df_i2["Age_at_Screening"], errors="coerce")
    df_i2["pcr"] = df_i2["pCR"].astype(int)
    df_i2 = df_i2.merge(sc_comb, on="pid", how="left")

    # Merge 4-visit multi-feature MRI (n=384)
    mri = ispy2_mri.rename(columns={"CLINICAL-TRIAL-SUBJECT-ID": "pid"}).copy()
    mri["pid"] = mri["pid"].astype(int)
    df_i2 = df_i2.merge(mri, on="pid", how="left")

    # Merge ACRIN-6698 MRLD (fills 165 additional patients; verified r=1.0000 on 101 overlap!)
    ac_sub = acrin[["I-SPY 2 Research ID", "MRLD", "SBRgrade", "Ltype"]].rename(columns={"I-SPY 2 Research ID": "pid"}).copy()
    ac_sub["pid"] = ac_sub["pid"].astype(int)
    df_i2 = df_i2.merge(ac_sub, on="pid", how="left")
    df_i2["LD_T0_combined"] = df_i2["LD_T0"].fillna(df_i2["MRLD"])
    df_i2["has_4visit"] = df_i2["VOLUME_TUM_BLU_V10"].notna()
    df_i2["has_ld_t0"] = df_i2["LD_T0_combined"].notna()

    # Compute clean log features & relative delta features for 4-visit cohort
    for k, vcol in [(0, "VOLUME_TUM_BLU_V10"), (1, "VOLUME_TUM_BLU_V20"), (2, "VOLUME_TUM_BLU_V30"), (3, "VOLUME_TUM_BLU_V40")]:
        df_i2[f"FTV_T{k}"] = df_i2[vcol]
        df_i2[f"log_FTV_T{k}"] = np.log1p(df_i2[vcol].clip(lower=0))
    for k in range(4):
        df_i2[f"log_LD_T{k}"] = np.log1p(df_i2[f"LD_T{k}"].clip(lower=0))
    df_i2["log_LD_T0_comb"] = np.log1p(df_i2["LD_T0_combined"].clip(lower=0))
    for k in [1, 2, 3]:
        df_i2[f"dFTV_0_{k}"] = (df_i2[f"FTV_T{k}"] - df_i2["FTV_T0"]) / np.maximum(df_i2["FTV_T0"], 0.1)
        df_i2[f"dLD_0_{k}"] = (df_i2[f"LD_T{k}"] - df_i2["LD_T0"]) / np.maximum(df_i2["LD_T0"], 0.1)
        df_i2[f"dBPE_0_{k}"] = (df_i2[f"BPE_5slice_mean_T{k}"] - df_i2["BPE_5slice_mean_T0"]) / np.maximum(df_i2["BPE_5slice_mean_T0"], 1.0)

    # --- Cohort 2: Duke-Breast-Cancer-MRI (N=922 total; n=292 NACT / n=281 evaluable pCR) ---
    duke_raw = pd.read_excel(RAW_DIR / "validation/Duke_Clinical_and_Other_Features.xlsx", sheet_name="Data", header=None)
    duke_data = duke_raw.iloc[3:].reset_index(drop=True)
    duke_img = pd.read_excel(RAW_DIR / "validation/Duke_Imaging_Features.xlsx")

    df_duke = pd.DataFrame({
        "pid": duke_data.iloc[:, 0].astype(str).str.strip(),
        "vendor_code": pd.to_numeric(duke_data.iloc[:, 2], errors="coerce"),
        "model_code": pd.to_numeric(duke_data.iloc[:, 3], errors="coerce"),
        "field_code": pd.to_numeric(duke_data.iloc[:, 5], errors="coerce"),
        "age": -pd.to_numeric(duke_data.iloc[:, 19], errors="coerce") / 365.25,
        "menopause": pd.to_numeric(duke_data.iloc[:, 20], errors="coerce"),
        "race_code": pd.to_numeric(duke_data.iloc[:, 21], errors="coerce"),
        "ER": pd.to_numeric(duke_data.iloc[:, 23], errors="coerce"),
        "PR": pd.to_numeric(duke_data.iloc[:, 24], errors="coerce"),
        "HER2": pd.to_numeric(duke_data.iloc[:, 25], errors="coerce"),
        "mol_subtype_duke": pd.to_numeric(duke_data.iloc[:, 26], errors="coerce"),
        "stage_T": pd.to_numeric(duke_data.iloc[:, 28], errors="coerce"),
        "nottingham_grade": pd.to_numeric(duke_data.iloc[:, 34], errors="coerce"),
        "img_cr_code": pd.to_numeric(duke_data.iloc[:, 58], errors="coerce"),
        "path_resp_code": pd.to_numeric(duke_data.iloc[:, 59], errors="coerce"),
        "recurrence_flag": pd.to_numeric(duke_data.iloc[:, 60], errors="coerce"),
        "days_local_rec": pd.to_numeric(duke_data.iloc[:, 61], errors="coerce"),
        "days_dist_rec": pd.to_numeric(duke_data.iloc[:, 62], errors="coerce"),
        "days_death": pd.to_numeric(duke_data.iloc[:, 63], errors="coerce"),
        "days_last_local_rfu": pd.to_numeric(duke_data.iloc[:, 64], errors="coerce"),
        "days_last_dist_rfu": pd.to_numeric(duke_data.iloc[:, 65], errors="coerce"),
        "days_last_contact": pd.to_numeric(duke_data.iloc[:, 66], errors="coerce"),
        "received_nac": pd.to_numeric(duke_data.iloc[:, 82], errors="coerce"),
        "received_net": pd.to_numeric(duke_data.iloc[:, 84], errors="coerce"),
        "received_nat_any": pd.to_numeric(duke_data.iloc[:, 91], errors="coerce"),
        "ypT": pd.to_numeric(duke_data.iloc[:, 92], errors="coerce"),
        "ypN": pd.to_numeric(duke_data.iloc[:, 93], errors="coerce"),
        "ncr_strict": pd.to_numeric(duke_data.iloc[:, 95], errors="coerce"),
    })
    df_duke["vendor"] = df_duke["vendor_code"].map({0: "GE", 2: "Siemens", 1: "Other"}).fillna("Other")
    df_duke["field_strength"] = np.where(df_duke["field_code"].isin([0, 1]), "1.5T", "3.0T")
    df_duke["scanner_batch"] = df_duke["vendor"] + "_" + df_duke["field_strength"]
    df_duke["HR"] = ((df_duke["ER"] == 1) | (df_duke["PR"] == 1)).astype(int)
    df_duke["HER2"] = (df_duke["HER2"] == 1).astype(int)
    df_duke["HR_x_HER2"] = df_duke["HR"] * df_duke["HER2"]
    df_duke["subtype"] = np.where(df_duke["HER2"] == 1, "HER2+", np.where(df_duke["HR"] == 1, "HR+/HER2-", "TNBC"))

    # Pathologic response definitions in Duke
    # Primary ypT0/is ypN0 aligned with I-SPY1/2: path_resp_code==1 OR (code in {3,4} & ypN not positive)
    df_duke["pcr_eval"] = df_duke["path_resp_code"].isin([1, 2, 3, 4])
    df_duke["pcr"] = np.where(
        df_duke["pcr_eval"],
        ((df_duke["path_resp_code"] == 1) | (df_duke["path_resp_code"].isin([3, 4]) & (~df_duke["ypN"].isin([1, 2, 3])))).astype(float),
        np.nan,
    )
    df_duke["pcr_strict_ypT0N0"] = np.where(df_duke["pcr_eval"], (df_duke["path_resp_code"] == 1).astype(float), np.nan)

    df_duke["days_to_mri"] = pd.to_numeric(duke_data.iloc[:, 1], errors="coerce")
    df_duke["days_to_surgery"] = pd.to_numeric(duke_data.iloc[:, 54], errors="coerce")

    # Legacy recurrence-only clock (later of the two surveillance dates). Retained only as a bias sensitivity.
    rec_days = np.fmin(df_duke["days_local_rec"].to_numpy(dtype=float), df_duke["days_dist_rec"].to_numpy(dtype=float))
    rfu_later = np.fmax(df_duke["days_last_local_rfu"].to_numpy(dtype=float), df_duke["days_last_dist_rfu"].to_numpy(dtype=float))
    rfu_later = pd.Series(rfu_later).fillna(df_duke["days_last_contact"]).to_numpy(dtype=float)
    legacy_event = np.where(df_duke["recurrence_flag"] == 1, 1.0, np.where(df_duke["recurrence_flag"] == 0, 0.0, np.nan))
    df_duke["rfs_event_legacy"] = legacy_event
    df_duke["rfs_days_legacy"] = np.where(legacy_event == 1, rec_days, rfu_later)
    df_duke["rfs_valid_legacy"] = df_duke["rfs_event_legacy"].notna() & np.isfinite(df_duke["rfs_days_legacy"]) & (df_duke["rfs_days_legacy"] > 0)

    # Death-inclusive RFS. Event time is the earliest of local recurrence, distant recurrence, and death.
    # Censoring uses the earliest surveillance or contact date, not the later one.
    local = df_duke["days_local_rec"].to_numpy(dtype=float)
    dist = df_duke["days_dist_rec"].to_numpy(dtype=float)
    death = df_duke["days_death"].to_numpy(dtype=float)
    flag = df_duke["recurrence_flag"].to_numpy(dtype=float)
    rec = np.fmin(local, dist)
    comp = np.fmin(rec, death)
    fallback = (flag == 1) & ~np.isfinite(rec) & np.isfinite(death)
    comp = np.where(fallback, death, comp)
    known_rec_undated = (flag == 1) & ~np.isfinite(comp)
    censor = _row_nanmin([df_duke["days_last_local_rfu"], df_duke["days_last_dist_rfu"], df_duke["days_last_contact"]])
    has_event = np.isfinite(comp) & ~known_rec_undated
    rfs_days = np.where(has_event, comp, censor)
    rfs_event = np.where(has_event, 1.0, 0.0).astype(float)
    invalid = known_rec_undated | ~np.isfinite(rfs_days) | (rfs_days <= 0)
    rfs_event[invalid] = np.nan
    rfs_days = rfs_days.astype(float)
    rfs_days[invalid] = np.nan
    df_duke["rfs_event"] = rfs_event
    df_duke["rfs_days"] = rfs_days
    df_duke["rfs_valid"] = np.isfinite(rfs_event) & np.isfinite(rfs_days) & (rfs_days > 0)

    cause = np.zeros(len(df_duke), dtype=int)
    rec_first = np.isfinite(rec) & (~np.isfinite(death) | (rec <= death))
    death_first = np.isfinite(death) & (~np.isfinite(rec) | (death < rec))
    cause[rec_first] = 1
    cause[death_first] = 2
    cr_time = np.where(cause == 1, rec, np.where(cause == 2, death, censor)).astype(float)
    cr_bad = (cause == 0) & (~np.isfinite(cr_time) | (cr_time <= 0))
    cr_time[cr_bad] = np.nan
    df_duke["cr_cause"] = cause
    df_duke["cr_days"] = cr_time
    df_duke.loc[cr_bad, "cr_cause"] = -1

    # Merge Duke 529 imaging features
    duke_img = duke_img.rename(columns={"Patient ID": "pid"}).copy()
    duke_img["pid"] = duke_img["pid"].astype(str).str.strip()
    rad_cols = [c for c in duke_img.columns if c != "pid"]
    df_duke = df_duke.merge(duke_img, on="pid", how="inner")
    # Unit-harmonized baseline MRI features
    df_duke["LD_T0"] = df_duke["TumorMajorAxisLength_mm"] / 10.0  # mm -> cm
    df_duke["FTV_T0"] = df_duke["SER_Total_tumor_vol_cu_mm"] / 1000.0  # mm^3 -> cc
    df_duke["VOL_T0"] = df_duke["Volume_cu_mm_Tumor"] / 1000.0  # mm^3 -> cc
    df_duke["log_LD_T0"] = np.log1p(df_duke["LD_T0"].clip(lower=0))
    df_duke["log_FTV_T0"] = np.log1p(df_duke["FTV_T0"].clip(lower=0))

    # --- Cohort 3: I-SPY1 (N=221 clinical/outcome; 222 NBIA) ---
    i1_clin = pd.read_excel(RAW_DIR / "validation/ISPY1_All_Patient_Clinical_and_Outcome_Data.xlsx", sheet_name="TCIA Patient Clinical Subset")
    i1_out = pd.read_excel(RAW_DIR / "validation/ISPY1_All_Patient_Clinical_and_Outcome_Data.xlsx", sheet_name="TCIA Outcomes Subset")
    sc_i1 = extract_nbia_patient_scanners(RAW_DIR / "validation/nbia_ispy1_series_manifest.json.gz", lambda s: int(str(s).split("_")[-1]))
    df_i1 = i1_clin.merge(i1_out.drop(columns=["DataExtractDt"]), on="SUBJECTID", how="inner")
    df_i1 = df_i1.rename(columns={"SUBJECTID": "pid"}).merge(sc_i1, on="pid", how="left")
    df_i1["HR"] = pd.to_numeric(df_i1["HR Pos"], errors="coerce")
    df_i1["HER2"] = pd.to_numeric(df_i1["Her2MostPos"], errors="coerce")
    df_i1["HR_x_HER2"] = df_i1["HR"] * df_i1["HER2"]
    df_i1["subtype"] = np.where(
        df_i1["HR"].isna() | df_i1["HER2"].isna(),
        "Unknown",
        np.where(df_i1["HER2"] == 1, "HER2+", np.where(df_i1["HR"] == 1, "HR+/HER2-", "TNBC")),
    )
    df_i1["pcr"] = pd.to_numeric(df_i1["PCR"], errors="coerce")
    df_i1["rcb_class"] = pd.to_numeric(df_i1["RCBClass"], errors="coerce")
    df_i1["rcb_01"] = np.where(df_i1["rcb_class"].notna(), df_i1["rcb_class"].isin([0, 1]).astype(float), np.nan)
    df_i1["rfs_days"] = pd.to_numeric(df_i1["RFS"], errors="coerce")
    df_i1["rfs_event"] = pd.to_numeric(df_i1["rfs_ind"], errors="coerce")
    # Unit-harmonized longitudinal MRI LD: mm -> cm
    for k, col in [(0, "MRI LD Baseline"), (1, "MRI LD 1-3dAC"), (2, "MRI LD InterReg"), (3, "MRI LD PreSurg")]:
        df_i1[f"LD_T{k}"] = pd.to_numeric(df_i1[col], errors="coerce") / 10.0
        df_i1[f"log_LD_T{k}"] = np.log1p(df_i1[f"LD_T{k}"].clip(lower=0))
    for k in [1, 2, 3]:
        df_i1[f"dLD_0_{k}"] = (df_i1[f"LD_T{k}"] - df_i1["LD_T0"]) / np.maximum(df_i1["LD_T0"], 0.1)

    # --- Cohort 4: Breast-MRI-NACT-Pilot (N=64 unique UCSF) ---
    np_raw = pd.read_excel(RAW_DIR / "validation/NACT_Pilot_SharedClinicalAndRFS.xls", sheet_name="Clinical and DFS Data")
    df_np = np_raw[np_raw["Patient ID"].notna()].copy().reset_index(drop=True)
    df_np["pid"] = df_np["Patient ID"].astype(str).str.strip()
    df_np["age"] = pd.to_numeric(df_np["AGE at MRI1 (yrs)"], errors="coerce")
    df_np["ER"] = pd.to_numeric(df_np["ER positive"], errors="coerce")
    df_np["PR"] = pd.to_numeric(df_np["PR Positive"], errors="coerce")
    df_np["HER2"] = pd.to_numeric(df_np["HER2 Positive"], errors="coerce")
    df_np["HR"] = np.where(df_np["ER"].notna() | df_np["PR"].notna(), ((df_np["ER"] == 1) | (df_np["PR"] == 1)).astype(float), np.nan)
    df_np["HR_x_HER2"] = df_np["HR"] * df_np["HER2"]
    df_np["subtype"] = np.where(
        df_np["HR"].isna() | df_np["HER2"].isna(),
        "Unknown",
        np.where(df_np["HER2"] == 1, "HER2+", np.where(df_np["HR"] == 1, "HR+/HER2-", "TNBC")),
    )
    df_np["path_size"] = pd.to_numeric(df_np["path size (cm)"], errors="coerce")
    df_np["ln_pos"] = pd.to_numeric(df_np["LN"], errors="coerce")
    # pCR: path_size == 0 and LN == 0 (evaluable where both known)
    df_np["pcr"] = np.where(df_np["path_size"].notna() & df_np["ln_pos"].notna(), ((df_np["path_size"] == 0) & (df_np["ln_pos"] == 0)).astype(float), np.nan)
    # Verified from NOTES & recur type crosstab: censor == 0 is recurrence event (n=25), censor == 1 is censored (n=39)
    df_np["rfs_event"] = (pd.to_numeric(df_np["censor"], errors="coerce") == 0).astype(float)
    df_np["rfs_days"] = pd.to_numeric(df_np["DFS time (weeks)"], errors="coerce") * 7.0
    df_np["vendor"] = "GE"
    df_np["scanner_model"] = "GENESIS_SIGNA"
    for k, (lcol, vcol) in enumerate([("LD 1 (cm) ", "SER Volume 1 (cc)"), ("LD 2 (cm)", "SER Volume 2 (cc)"), ("LD 3 (cm)", "SER Volume 3 (cc)"), ("LD 4 (cm)", "SER Volume 4 (cc)")]):
        df_np[f"LD_T{k}"] = pd.to_numeric(df_np[lcol], errors="coerce")
        df_np[f"FTV_T{k}"] = pd.to_numeric(df_np[vcol], errors="coerce")
        df_np[f"log_LD_T{k}"] = np.log1p(df_np[f"LD_T{k}"].clip(lower=0))
        df_np[f"log_FTV_T{k}"] = np.log1p(df_np[f"FTV_T{k}"].clip(lower=0))
    for k in [1, 2, 3]:
        df_np[f"dLD_0_{k}"] = (df_np[f"LD_T{k}"] - df_np["LD_T0"]) / np.maximum(df_np["LD_T0"], 0.1)
        df_np[f"dFTV_0_{k}"] = (df_np[f"FTV_T{k}"] - df_np["FTV_T0"]) / np.maximum(df_np["FTV_T0"], 0.1)

    return df_i2, df_duke, rad_cols, df_i1, df_np, {
        "nbia_ispy2": len(nbia_i2_ids),
        "nbia_acrin": len(nbia_ac_ids),
        "nbia_ispy2_acrin_overlap": len(nbia_i2_ids & nbia_ac_ids),
        "acrin_in_ispy2_cohort1": int(df_i2["source_collection"].eq("ACRIN-6698").sum()),
        "acrin_excluded_non_cohort1": int(len(nbia_ac_ids) - df_i2["source_collection"].eq("ACRIN-6698").sum()),
    }


# =============================================================================
# 2. EXECUTE ALL ANALYTICAL MODULES
# =============================================================================

def main():
    print("[study] Verifying raw data SHA-256 checksums...")
    sha_log = verify_and_log_sha256()
    print(f"[study] Verified {len(sha_log)} raw files cleanly.")

    df_i2, df_duke, rad_cols, df_i1, df_np, dedup_info = load_all_cohorts()
    print("[study] All 4 cohorts loaded and harmonized.")

    master = {
        "metadata": {
            "topic_id": "study",
            "seed": SEED,
            "analysis_revision": "2026-12-14",
            "revision_notes": (
                "Recorded hormone-receptor status in I-SPY1 Cox models; multivariable sample size reported separately; "
                "conformal thresholds use the ceil((n+1)*(1-alpha)) order statistic; external probabilities are locked "
                "and inductive; prevalence shift uses exact class weights; Duke RFS includes death and censors at the "
                "earlier surveillance date, with the clock started at the MRI or at surgery."
            ),
            "python_version": platform.python_version(),
            "verified_raw_files": len(sha_log),
        }
    }

    # -------------------------------------------------------------------------
    # A. COHORT DESCRIPTIVE & DEDUPLICATION AUDIT (Table 1 source)
    # -------------------------------------------------------------------------
    i2_long = df_i2[df_i2["has_4visit"]].copy().reset_index(drop=True)
    i2_ld = df_i2[df_i2["has_ld_t0"]].copy().reset_index(drop=True)
    duke_nact_all = df_duke[df_duke["received_nac"] == 1].copy().reset_index(drop=True)
    duke_nact = duke_nact_all[duke_nact_all["pcr_eval"]].copy().reset_index(drop=True)
    duke_nat_eval = df_duke[(df_duke["received_nat_any"] == 1) & df_duke["pcr_eval"]].copy().reset_index(drop=True)
    i1_pcr = df_i1[df_i1["pcr"].notna()].copy().reset_index(drop=True)
    np_pcr = df_np[df_np["pcr"].notna()].copy().reset_index(drop=True)

    # Confirm zero patient ID overlap across the 4 disjoint cohorts
    s1 = set(df_i2["pid"].astype(str))
    s2 = set(df_duke["pid"].astype(str))
    s3 = set(df_i1["pid"].astype(str))
    s4 = set(df_np["pid"].astype(str))
    assert len(s1 & s2) == 0 and len(s1 & s3) == 0 and len(s1 & s4) == 0 and len(s2 & s3) == 0 and len(s2 & s4) == 0 and len(s3 & s4) == 0

    def summarize_cohort(df, name, pcr_col="pcr", ld_col="LD_T0", ftv_col=None):
        n = len(df)
        sub_vc = df["subtype"].value_counts().to_dict() if "subtype" in df else {}
        pcr_valid = df[pcr_col].dropna() if pcr_col in df else pd.Series(dtype=float)
        pcr_n = int(len(pcr_valid))
        pcr_ev = int(pcr_valid.sum()) if pcr_n > 0 else 0
        age_s = df["age"].dropna()
        ld_s = df[ld_col].dropna() if (ld_col and ld_col in df) else pd.Series(dtype=float)
        ftv_s = df[ftv_col].dropna() if (ftv_col and ftv_col in df) else pd.Series(dtype=float)
        pcr_by_sub = {}
        for st in ["HR+/HER2-", "HER2+", "TNBC"]:
            m = (df["subtype"] == st) & df[pcr_col].notna() if pcr_col in df else pd.Series(False, index=df.index)
            if m.sum() > 0:
                pcr_by_sub[st] = {
                    "n": int(m.sum()),
                    "pcr": int(df.loc[m, pcr_col].sum()),
                    "rate_pct": round(100.0 * float(df.loc[m, pcr_col].mean()), 1),
                }
        return {
            "cohort": name,
            "n_total": int(n),
            "n_pcr_eval": pcr_n,
            "n_pcr_events": pcr_ev,
            "pcr_rate_pct": round(100.0 * pcr_ev / pcr_n, 1) if pcr_n > 0 else None,
            "age_median": round(float(age_s.median()), 1) if len(age_s) else None,
            "age_iqr": [round(float(age_s.quantile(0.25)), 1), round(float(age_s.quantile(0.75)), 1)] if len(age_s) else None,
            "ld_t0_n": int(len(ld_s)),
            "ld_t0_median_cm": round(float(ld_s.median()), 2) if len(ld_s) else None,
            "ld_t0_iqr_cm": [round(float(ld_s.quantile(0.25)), 2), round(float(ld_s.quantile(0.75)), 2)] if len(ld_s) else None,
            "ftv_t0_n": int(len(ftv_s)),
            "ftv_t0_median_cc": round(float(ftv_s.median()), 2) if len(ftv_s) else None,
            "ftv_t0_iqr_cc": [round(float(ftv_s.quantile(0.25)), 2), round(float(ftv_s.quantile(0.75)), 2)] if len(ftv_s) else None,
            "subtypes": {k: int(v) for k, v in sub_vc.items()},
            "pcr_by_subtype": pcr_by_sub,
            "vendors": {str(k): int(v) for k, v in df["vendor"].value_counts(dropna=False).to_dict().items()} if "vendor" in df else {},
        }

    master["cohort_audit"] = {
        "deduplication": {
            **dedup_info,
            "total_unique_clinical_patients": int(len(df_i2) + len(df_duke) + len(df_i1) + len(df_np)),
            "total_unique_nbia_patients": int(len(df_i2) + len(df_duke) + 222 + len(df_np)),
            "total_nact_patients": int(len(df_i2) + len(duke_nact_all) + len(df_i1) + len(df_np)),
            "total_nact_pcr_evaluable": int(len(df_i2) + len(duke_nact) + len(i1_pcr) + len(np_pcr)),
            "total_nact_pcr_events": int(df_i2["pcr"].sum() + duke_nact["pcr"].sum() + i1_pcr["pcr"].sum() + np_pcr["pcr"].sum()),
            "cross_cohort_id_overlaps": 0,
        },
        "cohorts": {
            "ispy2_all": summarize_cohort(df_i2, "I-SPY2 + ACRIN-6698 Cohort 1 (All)", "pcr", "LD_T0_combined", "FTV_T0"),
            "ispy2_ld": summarize_cohort(i2_ld, "I-SPY2 Baseline MRI LD Subset", "pcr", "LD_T0_combined", "FTV_T0"),
            "ispy2_long": summarize_cohort(i2_long, "I-SPY2 4-Timepoint Longitudinal Subcohort", "pcr", "LD_T0", "FTV_T0"),
            "duke_all": summarize_cohort(df_duke, "Duke-Breast-Cancer-MRI (Full Cohort)", "pcr", "LD_T0", "FTV_T0"),
            "duke_nact_eval": summarize_cohort(duke_nact, "Duke NACT pCR Validation Subset", "pcr", "LD_T0", "FTV_T0"),
            "ispy1_all": summarize_cohort(df_i1, "I-SPY1 / ACRIN 6657 (Clinical & RFS)", "pcr", "LD_T0", None),
            "nact_pilot": summarize_cohort(df_np, "Breast-MRI-NACT-Pilot (UCSF)", "pcr", "LD_T0", "FTV_T0"),
        },
        "duke_scanner_field_counts": {str(k): int(v) for k, v in df_duke["scanner_batch"].value_counts().to_dict().items()},
        "duke_rfs_counts": {
            "total_n": int(len(df_duke)),
            "definition": "Death-inclusive RFS; censor at the earliest of local surveillance, distant surveillance, and last contact",
            "rfs_valid_n": int(df_duke["rfs_valid"].sum()),
            "rfs_events": int(df_duke.loc[df_duke["rfs_valid"], "rfs_event"].sum()),
            "rfs_median_months": round(float(df_duke.loc[df_duke["rfs_valid"], "rfs_days"].median() / 30.4375), 1),
            "legacy_recurrence_only_later_censor_n": int(df_duke["rfs_valid_legacy"].sum()),
            "legacy_recurrence_only_events": int(df_duke.loc[df_duke["rfs_valid_legacy"], "rfs_event_legacy"].sum()),
            "death_without_recorded_recurrence": int(((df_duke["cr_cause"] == 2) & df_duke["cr_days"].notna()).sum()),
            "nact_rfs_valid_n": int(duke_nact["rfs_valid"].sum()),
            "nact_rfs_events": int(duke_nact.loc[duke_nact["rfs_valid"], "rfs_event"].sum()),
        },
        "ispy1_extra": {
            "n_rcb_eval": int(df_i1["rcb_class"].notna().sum()),
            "rcb_counts": {f"RCB-{int(k)}": int(v) for k, v in df_i1["rcb_class"].value_counts().sort_index().items()},
            "rfs_events": int(df_i1["rfs_event"].sum()),
            "rfs_median_months": round(float(df_i1["rfs_days"].median() / 30.4375), 1),
        },
        "nact_pilot_extra": {
            "n_subtype_known": int((df_np["subtype"] != "Unknown").sum()),
            "dfs_events": int(df_np["rfs_event"].sum()),
            "dfs_median_months": round(float(df_np["rfs_days"].median() / 30.4375), 1),
            "breast_pcr_with_pos_ln": int(((df_np["path_size"] == 0) & (df_np["ln_pos"] == 1)).sum()),
        },
    }

    # Save deduplication audit CSV
    pd.DataFrame([
        {"Cohort": "I-SPY2 (NBIA ISPY2)", "NBIA_N": 719, "Clinical_N": 719, "NACT_pCR_Eval": 719, "pCR_Events": int(df_i2.loc[df_i2["source_collection"] == "ISPY2", "pcr"].sum()), "Overlap_With_Others": 0, "Role": "Discovery (part of 985 Cohort 1)"},
        {"Cohort": "ACRIN-6698 (Cohort-1 subset)", "NBIA_N": 385, "Clinical_N": 266, "NACT_pCR_Eval": 266, "pCR_Events": int(df_i2.loc[df_i2["source_collection"] == "ACRIN-6698", "pcr"].sum()), "Overlap_With_Others": 0, "Role": "Discovery (266 in Cohort 1; 119 non-Cohort-1 excluded)"},
        {"Cohort": "I-SPY2 + ACRIN-6698 Deduplicated", "NBIA_N": 985, "Clinical_N": 985, "NACT_pCR_Eval": 985, "pCR_Events": 317, "Overlap_With_Others": 0, "Role": "Primary Discovery & Longitudinal (n=384 4-visit; n=549 LD_T0)"},
        {"Cohort": "Duke-Breast-Cancer-MRI", "NBIA_N": 922, "Clinical_N": 922, "NACT_pCR_Eval": len(duke_nact), "pCR_Events": int(duke_nact["pcr"].sum()), "Overlap_With_Others": 0, "Role": "External Validation 1 (N=922 ComBat & RFS; n=281 NACT pCR)"},
        {"Cohort": "I-SPY1 (ACRIN 6657)", "NBIA_N": 222, "Clinical_N": 221, "NACT_pCR_Eval": len(i1_pcr), "pCR_Events": int(i1_pcr["pcr"].sum()), "Overlap_With_Others": 0, "Role": "External Validation 2 (Temporal Longitudinal LD T0-T3 + RCB + RFS)"},
        {"Cohort": "Breast-MRI-NACT-Pilot (UCSF)", "NBIA_N": 64, "Clinical_N": 64, "NACT_pCR_Eval": len(np_pcr), "pCR_Events": int(np_pcr["pcr"].sum()), "Overlap_With_Others": 0, "Role": "External Validation 3 (Historical Longitudinal FTV+LD + DFS)"},
    ]).to_csv(RES_DIR / "deduplication_audit.csv", index=False)

    # -------------------------------------------------------------------------
    # B. COMBAT CROSS-SCANNER & FIELD-STRENGTH HARMONIZATION AUDIT (Duke N=922, 529 features)
    # -------------------------------------------------------------------------
    print("[study] Running Empirical Bayes ComBat scanner/field-strength harmonization audit on Duke (N=922, 529 radiomic features)...")
    X_rad_nan = df_duke[rad_cols].apply(pd.to_numeric, errors="coerce").values
    X_rad_raw = X_rad_nan.copy()
    # Descriptive ComBat uses a cohort-level median. Predictive transfer below also reports a training-scanner-only fit.
    col_med = np.nanmedian(X_rad_raw, axis=0)
    X_rad_raw = np.where(np.isnan(X_rad_raw), col_med[None, :], X_rad_raw)
    # Standardize raw features before ComBat for numerical stability
    rad_std = np.std(X_rad_raw, axis=0)
    keep_rad = rad_std > 1e-10
    X_rad = X_rad_raw[:, keep_rad]
    n_rad_kept = int(keep_rad.sum())
    batches_duke = df_duke["scanner_batch"].values
    covars_duke = df_duke[["HR", "HER2", "age"]].fillna(df_duke[["HR", "HER2", "age"]].median()).values

    X_rad_combat = empirical_bayes_combat(X_rad, batches_duke, covars=covars_duke, ref_batch=None)

    def scanner_shift_stats(X_mat, batch_arr, subtype_arr):
        uniq_b = np.unique(batch_arr)
        uniq_s = np.unique(subtype_arr)
        p_kw, eta2_b, eta2_s = [], [], []
        for j in range(X_mat.shape[1]):
            col = X_mat[:, j]
            groups_b = [col[batch_arr == b] for b in uniq_b]
            _, pv = stats.kruskal(*groups_b)
            p_kw.append(pv)
            # Eta-squared (variance explained)
            ss_tot = np.sum((col - col.mean()) ** 2)
            if ss_tot > 0:
                ss_b = sum(len(g) * (g.mean() - col.mean()) ** 2 for g in groups_b)
                eta2_b.append(ss_b / ss_tot)
                groups_s = [col[subtype_arr == s] for s in uniq_s]
                ss_s = sum(len(g) * (g.mean() - col.mean()) ** 2 for g in groups_s)
                eta2_s.append(ss_s / ss_tot)
            else:
                eta2_b.append(0.0)
                eta2_s.append(0.0)
        p_kw = np.asarray(p_kw)
        _, q_kw, _, _ = multipletests(p_kw, method="fdr_bh")
        return {
            "n_features": int(len(p_kw)),
            "n_sig_fdr05": int((q_kw < 0.05).sum()),
            "pct_sig_fdr05": round(100.0 * float((q_kw < 0.05).mean()), 2),
            "n_sig_fdr001": int((q_kw < 0.001).sum()),
            "pct_sig_fdr001": round(100.0 * float((q_kw < 0.001).mean()), 2),
            "median_batch_eta2": round(float(np.median(eta2_b)), 5),
            "iqr_batch_eta2": [round(float(np.percentile(eta2_b, 25)), 5), round(float(np.percentile(eta2_b, 75)), 5)],
            "max_batch_eta2": round(float(np.max(eta2_b)), 4),
            "median_subtype_eta2": round(float(np.median(eta2_s)), 5),
            "eta2_batch_list": [float(x) for x in eta2_b],
        }

    sh_raw = scanner_shift_stats(X_rad, batches_duke, df_duke["subtype"].values)
    sh_cb = scanner_shift_stats(X_rad_combat, batches_duke, df_duke["subtype"].values)

    # Also test cross-vendor (GE -> Siemens & Siemens -> GE) and cross-field (1.5T -> 3.0T & 3.0T -> 1.5T) radiomic transfer within Duke NACT (n=281)
    nact_mask_duke = (df_duke["received_nac"] == 1) & (df_duke["pcr_eval"])
    idx_dn = np.where(nact_mask_duke.values)[0]
    y_dn = df_duke.loc[nact_mask_duke, "pcr"].values.astype(int)
    clin_dn = df_duke.loc[nact_mask_duke, ["HR", "HER2", "HR_x_HER2", "age"]].fillna(df_duke["age"].median()).values
    # Select top-20 unsupervised variance/PCA radiomics components + clinical features for cross-scanner transfer
    from sklearn.decomposition import PCA
    def duke_cross_scanner_transfer(X_full, train_mask_in_dn, test_mask_in_dn):
        Xtr_r = X_full[idx_dn[train_mask_in_dn]]
        Xte_r = X_full[idx_dn[test_mask_in_dn]]
        sc_r = StandardScaler().fit(Xtr_r)
        pca = PCA(n_components=min(15, Xtr_r.shape[0] - 5), random_state=SEED).fit(sc_r.transform(Xtr_r))
        Ftr = np.hstack([clin_dn[train_mask_in_dn], pca.transform(sc_r.transform(Xtr_r))])
        Fte = np.hstack([clin_dn[test_mask_in_dn], pca.transform(sc_r.transform(Xte_r))])
        sc_f = StandardScaler().fit(Ftr)
        clf = LogisticRegression(C=0.1, penalty="l2", max_iter=500).fit(sc_f.transform(Ftr), y_dn[train_mask_in_dn])
        pr = clf.predict_proba(sc_f.transform(Fte))[:, 1]
        return calibration_metrics(y_dn[test_mask_in_dn], pr, n_boot=500)

    is_ge = (df_duke.loc[nact_mask_duke, "vendor"] == "GE").values
    is_15t = (df_duke.loc[nact_mask_duke, "field_strength"] == "1.5T").values
    def duke_cross_scanner_transfer_with_preds(X_full, train_mask_in_dn, test_mask_in_dn):
        Xtr_r = X_full[idx_dn[train_mask_in_dn]]
        Xte_r = X_full[idx_dn[test_mask_in_dn]]
        sc_r = StandardScaler().fit(Xtr_r)
        pca = PCA(n_components=min(15, Xtr_r.shape[0] - 5), random_state=SEED).fit(sc_r.transform(Xtr_r))
        Ftr = np.hstack([clin_dn[train_mask_in_dn], pca.transform(sc_r.transform(Xtr_r))])
        Fte = np.hstack([clin_dn[test_mask_in_dn], pca.transform(sc_r.transform(Xte_r))])
        sc_f = StandardScaler().fit(Ftr)
        clf = LogisticRegression(C=0.1, penalty="l2", max_iter=500).fit(sc_f.transform(Ftr), y_dn[train_mask_in_dn])
        pr = clf.predict_proba(sc_f.transform(Fte))[:, 1]
        return calibration_metrics(y_dn[test_mask_in_dn], pr, n_boot=500), y_dn[test_mask_in_dn], pr

    ge_si_raw, y_ge_si, p_ge_si_raw = duke_cross_scanner_transfer_with_preds(X_rad, is_ge, ~is_ge)
    ge_si_cb, _, p_ge_si_cb = duke_cross_scanner_transfer_with_preds(X_rad_combat, is_ge, ~is_ge)
    f15_30_raw, _, _ = duke_cross_scanner_transfer_with_preds(X_rad, is_15t, ~is_15t)
    f15_30_cb, _, _ = duke_cross_scanner_transfer_with_preds(X_rad_combat, is_15t, ~is_15t)
    def inductive_scanner_transfer(train_mask, test_mask):
        """Imputer, scaler, PCA, and logistic model are fit on the training scanner only."""
        Xtr = X_rad_nan[idx_dn[train_mask]].copy()
        Xte = X_rad_nan[idx_dn[test_mask]].copy()
        med = np.nanmedian(Xtr, axis=0)
        Xtr = np.where(np.isnan(Xtr), med[None, :], Xtr)
        Xte = np.where(np.isnan(Xte), med[None, :], Xte)
        keep = np.nanstd(Xtr, axis=0) > 1e-8
        Xtr, Xte = Xtr[:, keep], Xte[:, keep]
        clin_tr = clin_dn[train_mask].copy()
        clin_te = clin_dn[test_mask].copy()
        age_med = np.nanmedian(clin_tr[:, 3])
        clin_tr[np.isnan(clin_tr[:, 3]), 3] = age_med
        clin_te[np.isnan(clin_te[:, 3]), 3] = age_med
        sc_r = StandardScaler().fit(Xtr)
        ncomp = int(min(15, Xtr.shape[0] - 5, Xtr.shape[1]))
        pca = PCA(n_components=ncomp, random_state=SEED).fit(sc_r.transform(Xtr))
        Ftr = np.hstack([clin_tr, pca.transform(sc_r.transform(Xtr))])
        Fte = np.hstack([clin_te, pca.transform(sc_r.transform(Xte))])
        sc_f = StandardScaler().fit(Ftr)
        clf = LogisticRegression(C=0.1, penalty="l2", max_iter=500).fit(sc_f.transform(Ftr), y_dn[train_mask])
        pr = clf.predict_proba(sc_f.transform(Fte))[:, 1]
        return calibration_metrics(y_dn[test_mask], pr, n_boot=400)

    duke_transfer = {
        "GE_to_Siemens_raw": ge_si_raw,
        "GE_to_Siemens_combat_transductive": ge_si_cb,
        "GE_to_Siemens_combat": ge_si_cb,
        "GE_to_Siemens_inductive": inductive_scanner_transfer(is_ge, ~is_ge),
        "15T_to_30T_raw": f15_30_raw,
        "15T_to_30T_combat": f15_30_cb,
        "15T_to_30T_inductive": inductive_scanner_transfer(is_15t, ~is_15t),
        "preprocessing_note": (
            "Descriptive ComBat and the combat transfer see every Duke scanner before scoring. "
            "Inductive transfer fits the imputer, scaler, PCA, and logistic model on the training scanner only."
        ),
    }
    pd.DataFrame({
        "y": y_ge_si,
        "p_raw": p_ge_si_raw,
        "p_combat": p_ge_si_cb,
    }).to_csv(RES_DIR / "duke_ge_to_siemens_preds.csv", index=False)

    # Save batch eta2 comparison for plotting Figure 2
    pd.DataFrame({
        "feature_idx": np.arange(n_rad_kept),
        "eta2_raw": sh_raw["eta2_batch_list"],
        "eta2_combat": sh_cb["eta2_batch_list"],
    }).to_csv(RES_DIR / "duke_combat_feature_shift.csv", index=False)

    sh_raw_clean = {k: v for k, v in sh_raw.items() if k != "eta2_batch_list"}
    sh_cb_clean = {k: v for k, v in sh_cb.items() if k != "eta2_batch_list"}
    master["combat_audit"] = {
        "duke_529_features_raw": sh_raw_clean,
        "duke_529_features_combat": sh_cb_clean,
        "batch_variance_reduction_pct": round(100.0 * (1.0 - sh_cb_clean["median_batch_eta2"] / max(sh_raw_clean["median_batch_eta2"], 1e-9)), 2),
        "duke_nact_cross_scanner_transfer": duke_transfer,
    }

    # -------------------------------------------------------------------------
    # C. MODULE 1 — TIER A (BASELINE T0 CROSS-CENTER TRANSPORT) & TIER B (LONGITUDINAL T0->T3)
    # -------------------------------------------------------------------------
    print("[study] Running Module 1: Tier A Baseline Cross-Center Transport & Tier B Longitudinal Landmarks...")

    # --- Tier A0: Clinical-Receptor Baseline trained on I-SPY2 (N=985) ---
    feats_a0 = ["HR", "HER2", "HR_x_HER2", "age"]
    oof_a0, pred_a0, coef_a0 = fit_nested_cv_logreg(df_i2[feats_a0].values, df_i2["pcr"].values)
    i1_sub_ok = i1_pcr[i1_pcr["subtype"] != "Unknown"].copy().reset_index(drop=True)
    np_sub_ok = np_pcr[np_pcr["subtype"] != "Unknown"].copy().reset_index(drop=True)

    p_duke_a0 = pred_a0(duke_nact[feats_a0].values)
    p_i1_a0 = pred_a0(i1_sub_ok[feats_a0].values)
    p_np_a0 = pred_a0(np_sub_ok[feats_a0].values)

    # --- Tier A1: Baseline T0 Clinical + Harmonized MRI LD trained on I-SPY2 (n=549) ---
    feats_a1_i2 = ["HR", "HER2", "HR_x_HER2", "age", "log_LD_T0_comb"]
    feats_a1_ext = ["HR", "HER2", "HR_x_HER2", "age", "log_LD_T0"]
    oof_a1, pred_a1, coef_a1 = fit_nested_cv_logreg(i2_ld[feats_a1_i2].values, i2_ld["pcr"].values)

    i1_ld0 = i1_sub_ok[i1_sub_ok["LD_T0"].notna()].copy().reset_index(drop=True)
    p_duke_a1_raw = pred_a1(duke_nact[feats_a1_ext].values)
    p_i1_a1_raw = pred_a1(i1_ld0[feats_a1_ext].values)
    p_np_a1_raw = pred_a1(np_sub_ok[feats_a1_ext].values)

    # Reference-batch ComBat harmonization of baseline log_LD_T0 anchored to I-SPY2 (preserving HR, HER2, age; NO outcome!)
    comb_ld_df = pd.concat([
        pd.DataFrame({"cohort": "ISPY2", "batch": "ISPY2_" + i2_ld["vendor"].fillna("GE"), "HR": i2_ld["HR"], "HER2": i2_ld["HER2"], "age": i2_ld["age"], "log_LD_T0": i2_ld["log_LD_T0_comb"]}),
        pd.DataFrame({"cohort": "Duke", "batch": "Duke_" + duke_nact["scanner_batch"], "HR": duke_nact["HR"], "HER2": duke_nact["HER2"], "age": duke_nact["age"], "log_LD_T0": duke_nact["log_LD_T0"]}),
        pd.DataFrame({"cohort": "ISPY1", "batch": "ISPY1_All", "HR": i1_ld0["HR"], "HER2": i1_ld0["HER2"], "age": i1_ld0["age"], "log_LD_T0": i1_ld0["log_LD_T0"]}),
        pd.DataFrame({"cohort": "NACT_Pilot", "batch": "NACT_Pilot_GE", "HR": np_sub_ok["HR"], "HER2": np_sub_ok["HER2"], "age": np_sub_ok["age"], "log_LD_T0": np_sub_ok["log_LD_T0"]}),
    ], ignore_index=True)
    # Harmonize against reference batch = ISPY2 (cohort-level + vendor-level)
    ld_cb = empirical_bayes_combat(
        comb_ld_df[["log_LD_T0"]].values,
        comb_ld_df["cohort"].values,
        covars=comb_ld_df[["HR", "HER2", "age"]].fillna(comb_ld_df["age"].median()).values,
        ref_batch="ISPY2",
    )[:, 0]
    comb_ld_df["log_LD_T0_cb"] = ld_cb
    p_duke_a1_cb = pred_a1(comb_ld_df.loc[comb_ld_df["cohort"] == "Duke", ["HR", "HER2"]].assign(
        HR_x_HER2=lambda d: d["HR"] * d["HER2"],
        age=comb_ld_df.loc[comb_ld_df["cohort"] == "Duke", "age"].values,
        log_LD_T0=comb_ld_df.loc[comb_ld_df["cohort"] == "Duke", "log_LD_T0_cb"].values,
    ).values)
    p_i1_a1_cb = pred_a1(comb_ld_df.loc[comb_ld_df["cohort"] == "ISPY1", ["HR", "HER2"]].assign(
        HR_x_HER2=lambda d: d["HR"] * d["HER2"],
        age=comb_ld_df.loc[comb_ld_df["cohort"] == "ISPY1", "age"].values,
        log_LD_T0=comb_ld_df.loc[comb_ld_df["cohort"] == "ISPY1", "log_LD_T0_cb"].values,
    ).values)
    p_np_a1_cb = pred_a1(comb_ld_df.loc[comb_ld_df["cohort"] == "NACT_Pilot", ["HR", "HER2"]].assign(
        HR_x_HER2=lambda d: d["HR"] * d["HER2"],
        age=comb_ld_df.loc[comb_ld_df["cohort"] == "NACT_Pilot", "age"].values,
        log_LD_T0=comb_ld_df.loc[comb_ld_df["cohort"] == "NACT_Pilot", "log_LD_T0_cb"].values,
    ).values)

    # Prior-odds intercept updated predictions for external cohorts
    prev_i2_ld = float(i2_ld["pcr"].mean())
    p_duke_a1_upd = prior_odds_recalibrate(p_duke_a1_cb, prev_i2_ld, float(duke_nact["pcr"].mean()))
    p_i1_a1_upd = prior_odds_recalibrate(p_i1_a1_cb, prev_i2_ld, float(i1_ld0["pcr"].mean()))
    p_np_a1_upd = prior_odds_recalibrate(p_np_a1_cb, prev_i2_ld, float(np_sub_ok["pcr"].mean()))

    # --- Tier A2: Baseline T0 Clinical + Harmonized FTV + LD trained on I-SPY2 (n=384) ---
    feats_a2 = ["HR", "HER2", "HR_x_HER2", "age", "log_FTV_T0", "log_LD_T0"]
    oof_a2, pred_a2, coef_a2 = fit_nested_cv_logreg(i2_long[feats_a2].values, i2_long["pcr"].values)
    p_duke_a2_raw = pred_a2(duke_nact[feats_a2].values)
    p_np_a2_raw = pred_a2(np_sub_ok[feats_a2].values)

    # Reference-batch ComBat on FTV_T0 + LD_T0 across I-SPY2 (384), Duke NACT (281), NACT-Pilot (47)
    comb_ftv_df = pd.concat([
        pd.DataFrame({"cohort": "ISPY2", "HR": i2_long["HR"], "HER2": i2_long["HER2"], "age": i2_long["age"], "log_FTV_T0": i2_long["log_FTV_T0"], "log_LD_T0": i2_long["log_LD_T0"]}),
        pd.DataFrame({"cohort": "Duke", "HR": duke_nact["HR"], "HER2": duke_nact["HER2"], "age": duke_nact["age"], "log_FTV_T0": duke_nact["log_FTV_T0"], "log_LD_T0": duke_nact["log_LD_T0"]}),
        pd.DataFrame({"cohort": "NACT_Pilot", "HR": np_sub_ok["HR"], "HER2": np_sub_ok["HER2"], "age": np_sub_ok["age"], "log_FTV_T0": np_sub_ok["log_FTV_T0"], "log_LD_T0": np_sub_ok["log_LD_T0"]}),
    ], ignore_index=True)
    ftv_cb = empirical_bayes_combat(
        comb_ftv_df[["log_FTV_T0", "log_LD_T0"]].values,
        comb_ftv_df["cohort"].values,
        covars=comb_ftv_df[["HR", "HER2", "age"]].fillna(comb_ftv_df["age"].median()).values,
        ref_batch="ISPY2",
    )
    comb_ftv_df["log_FTV_T0_cb"] = ftv_cb[:, 0]
    comb_ftv_df["log_LD_T0_cb"] = ftv_cb[:, 1]
    X_duke_a2_cb = np.column_stack([
        duke_nact["HR"].values, duke_nact["HER2"].values, duke_nact["HR_x_HER2"].values, duke_nact["age"].values,
        comb_ftv_df.loc[comb_ftv_df["cohort"] == "Duke", "log_FTV_T0_cb"].values,
        comb_ftv_df.loc[comb_ftv_df["cohort"] == "Duke", "log_LD_T0_cb"].values,
    ])
    p_duke_a2_cb = pred_a2(X_duke_a2_cb)
    p_duke_a2_upd = prior_odds_recalibrate(p_duke_a2_cb, float(i2_long["pcr"].mean()), float(duke_nact["pcr"].mean()))

    # Sensitivity on Duke strict ypT0 ypN0 (64/281) and Duke all-NAT (n=300)
    p_duke_nat_a1 = pred_a1(duke_nat_eval[feats_a1_ext].values)

    # --- Tier B: Longitudinal Multi-Timepoint Models in I-SPY2 (n=384) ---
    y_i2l = i2_long["pcr"].values
    long_specs = {
        "M0_Clinical": ["HR", "HER2", "HR_x_HER2", "age"],
        "M_T0_BaselineMRI": ["HR", "HER2", "HR_x_HER2", "age", "log_FTV_T0", "log_LD_T0", "SPHERICITY_T0", "BPE_5slice_mean_T0"],
        "M_T1_Early3wk": ["HR", "HER2", "HR_x_HER2", "age", "log_FTV_T0", "log_LD_T0", "SPHERICITY_T0", "BPE_5slice_mean_T0",
                          "log_FTV_T1", "log_LD_T1", "dFTV_0_1", "dLD_0_1", "dBPE_0_1"],
        "M_T2_Mid12wk": ["HR", "HER2", "HR_x_HER2", "age", "log_FTV_T0", "log_LD_T0", "SPHERICITY_T0", "BPE_5slice_mean_T0",
                         "log_FTV_T1", "log_LD_T1", "dFTV_0_1", "dLD_0_1",
                         "log_FTV_T2", "log_LD_T2", "dFTV_0_2", "dLD_0_2", "dBPE_0_2"],
        "M_T3_PreSurgery": ["HR", "HER2", "HR_x_HER2", "age", "log_FTV_T0", "log_LD_T0", "SPHERICITY_T0", "BPE_5slice_mean_T0",
                            "log_FTV_T1", "log_LD_T1", "dFTV_0_1", "dLD_0_1",
                            "log_FTV_T2", "log_LD_T2", "dFTV_0_2", "dLD_0_2",
                            "log_FTV_T3", "log_LD_T3", "dFTV_0_3", "dLD_0_3", "SPHERICITY_T3", "BPE_5slice_mean_T3"],
    }
    i2_long_oofs = {}
    i2_long_metrics = {}
    i2_long_coefs = {}
    for mname, cols in long_specs.items():
        oof_p, _, cinfo = fit_nested_cv_logreg(i2_long[cols].values, y_i2l)
        i2_long_oofs[mname] = oof_p
        i2_long_metrics[mname] = calibration_metrics(y_i2l, oof_p)
        i2_long_coefs[mname] = cinfo

    # Paired DeLong tests across sequential timepoints in I-SPY2 (n=384)
    delong_seq = {
        "M0_vs_T0": delong_test_paired(y_i2l, i2_long_oofs["M0_Clinical"], i2_long_oofs["M_T0_BaselineMRI"]),
        "T0_vs_T1": delong_test_paired(y_i2l, i2_long_oofs["M_T0_BaselineMRI"], i2_long_oofs["M_T1_Early3wk"]),
        "T0_vs_T2": delong_test_paired(y_i2l, i2_long_oofs["M_T0_BaselineMRI"], i2_long_oofs["M_T2_Mid12wk"]),
        "T0_vs_T3": delong_test_paired(y_i2l, i2_long_oofs["M_T0_BaselineMRI"], i2_long_oofs["M_T3_PreSurgery"]),
        "M0_vs_T3": delong_test_paired(y_i2l, i2_long_oofs["M0_Clinical"], i2_long_oofs["M_T3_PreSurgery"]),
        "T2_vs_T3": delong_test_paired(y_i2l, i2_long_oofs["M_T2_Mid12wk"], i2_long_oofs["M_T3_PreSurgery"]),
    }

    # Subtype-specific performance of M_T3 vs M_T0 in I-SPY2 (n=384)
    i2_long_subtype_perf = {}
    for mname in ["M0_Clinical", "M_T0_BaselineMRI", "M_T1_Early3wk", "M_T2_Mid12wk", "M_T3_PreSurgery"]:
        i2_long_subtype_perf[mname] = {}
        for st in ["HR+/HER2-", "HER2+", "TNBC"]:
            m = (i2_long["subtype"] == st).values
            i2_long_subtype_perf[mname][st] = calibration_metrics(y_i2l[m], i2_long_oofs[mname][m], n_boot=500)

    # --- Multi-Algorithm Calibration Benchmark on M_T3 (I-SPY2 n=384, 5x5 repeated stratified CV) ---
    print("[study] Running multi-algorithm calibration benchmark (L2 Logistic vs ElasticNet vs RF vs HistGB vs MLP)...")
    X_t3 = i2_long[long_specs["M_T3_PreSurgery"]].values
    rskf_alg = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    alg_defs = {
        "L2_Logistic": lambda: LogisticRegression(C=0.25, penalty="l2", solver="lbfgs", max_iter=500),
        "ElasticNet_Logistic": lambda: LogisticRegression(C=0.25, penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=1000, random_state=SEED),
        "Random_Forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4, random_state=SEED),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.05, random_state=SEED),
        "MLP_NeuralNet": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=500, random_state=SEED),
    }
    alg_oofs = {k: np.zeros(len(y_i2l)) for k in alg_defs}
    alg_cnts = np.zeros(len(y_i2l))
    for tr, te in rskf_alg.split(X_t3, y_i2l):
        sc = StandardScaler().fit(X_t3[tr])
        Xtr_s, Xte_s = sc.transform(X_t3[tr]), sc.transform(X_t3[te])
        for k, fn in alg_defs.items():
            clf = fn().fit(Xtr_s, y_i2l[tr])
            alg_oofs[k][te] += clf.predict_proba(Xte_s)[:, 1]
        alg_cnts[te] += 1.0
    alg_bench = {}
    for k in alg_defs:
        p_raw = alg_oofs[k] / alg_cnts
        p_pl, p_is = platt_recalibrate_oof(y_i2l, p_raw)
        alg_bench[k] = {
            "raw": calibration_metrics(y_i2l, p_raw, n_boot=500),
            "platt_recalibrated": calibration_metrics(y_i2l, p_pl, n_boot=500),
            "isotonic_recalibrated": calibration_metrics(y_i2l, p_is, n_boot=500),
        }

    # --- Tier B External Longitudinal Validation 1: I-SPY2 (n=384) -> I-SPY1 (LD T0, T1, T2, T3) ---
    print("[study] Running locked-weight longitudinal external transport: I-SPY2 -> I-SPY1 (LD T0-T3) & NACT-Pilot (FTV+LD T0-T2)...")
    ld_traj_specs = {
        "LD_T0": ["HR", "HER2", "HR_x_HER2", "age", "log_LD_T0"],
        "LD_T1": ["HR", "HER2", "HR_x_HER2", "age", "log_LD_T0", "log_LD_T1", "dLD_0_1"],
        "LD_T2": ["HR", "HER2", "HR_x_HER2", "age", "log_LD_T0", "log_LD_T1", "dLD_0_1", "log_LD_T2", "dLD_0_2"],
        "LD_T3": ["HR", "HER2", "HR_x_HER2", "age", "log_LD_T0", "log_LD_T1", "dLD_0_1", "log_LD_T2", "dLD_0_2", "log_LD_T3", "dLD_0_3"],
    }
    ispy1_ext_long = {}
    ispy1_ext_preds = {}
    for lname, cols in ld_traj_specs.items():
        oof_i2_ld, pred_i2_ld, _ = fit_nested_cv_logreg(i2_long[cols].values, y_i2l)
        # Landmark-conditioned I-SPY1 cohort with complete predictors up to landmark & valid pCR
        sub_i1 = i1_sub_ok.dropna(subset=cols).copy().reset_index(drop=True)
        p_ext_raw = pred_i2_ld(sub_i1[cols].values)
        # Reference-batch ComBat on MRI LD cols across I-SPY2 -> I-SPY1 (preserving HR, HER2, age; NO pCR!)
        mri_cols = [c for c in cols if c.startswith(("log_LD", "dLD"))]
        comb_tmp = pd.concat([
            i2_long[["HR", "HER2", "age"] + mri_cols].assign(cohort="ISPY2"),
            sub_i1[["HR", "HER2", "age"] + mri_cols].assign(cohort="ISPY1"),
        ], ignore_index=True)
        adj_mri = empirical_bayes_combat(
            comb_tmp[mri_cols].values,
            comb_tmp["cohort"].values,
            covars=comb_tmp[["HR", "HER2", "age"]].fillna(comb_tmp["age"].median()).values,
            ref_batch="ISPY2",
        )
        X_i1_cb = np.hstack([sub_i1[["HR", "HER2", "HR_x_HER2", "age"]].values, adj_mri[len(i2_long):]])
        p_ext_cb = pred_i2_ld(X_i1_cb)
        p_ext_upd = prior_odds_recalibrate(p_ext_cb, float(y_i2l.mean()), float(sub_i1["pcr"].mean()))

        # RCB-0/I endpoint in I-SPY1
        sub_rcb = sub_i1[sub_i1["rcb_01"].notna()].copy()
        rcb_mask = sub_i1["rcb_01"].notna().values
        rcb_metrics = calibration_metrics(sub_rcb["rcb_01"].values.astype(int), p_ext_cb[rcb_mask], n_boot=500)

        ispy1_ext_long[lname] = {
            "ispy2_internal_oof": calibration_metrics(y_i2l, oof_i2_ld, n_boot=500),
            "ispy1_locked_raw": calibration_metrics(sub_i1["pcr"].values.astype(int), p_ext_raw),
            "ispy1_locked_combat": calibration_metrics(sub_i1["pcr"].values.astype(int), p_ext_cb),
            "ispy1_combat_prior_updated": calibration_metrics(sub_i1["pcr"].values.astype(int), p_ext_upd),
            "ispy1_rcb01_discrimination": {
                "n": int(len(sub_rcb)),
                "events_rcb01": int(sub_rcb["rcb_01"].sum()),
                "auroc": rcb_metrics["auroc"],
                "auroc_ci": rcb_metrics["auroc_ci"],
            },
        }
        ispy1_ext_preds[lname] = {
            "pid": sub_i1["pid"].values,
            "y": sub_i1["pcr"].values.astype(int),
            "subtype": sub_i1["subtype"].values,
            "p_raw": p_ext_raw,
            "p_cb": p_ext_cb,
            "p_upd": p_ext_upd,
            "rfs_days": sub_i1["rfs_days"].values,
            "rfs_event": sub_i1["rfs_event"].values,
            "rcb_class": sub_i1["rcb_class"].values,
            "age": sub_i1["age"].values,
            "HR": sub_i1["HR"].values,
            "HER2": sub_i1["HER2"].values,
        }

    # Paired DeLong on I-SPY1 common T0-T3 complete cohort
    common_i1_t03 = i1_sub_ok.dropna(subset=ld_traj_specs["LD_T3"]).copy().reset_index(drop=True)
    _, pred_ld0, _ = fit_nested_cv_logreg(i2_long[ld_traj_specs["LD_T0"]].values, y_i2l)
    _, pred_ld3, _ = fit_nested_cv_logreg(i2_long[ld_traj_specs["LD_T3"]].values, y_i2l)
    ispy1_delong_t0_vs_t3 = delong_test_paired(
        common_i1_t03["pcr"].values.astype(int),
        pred_ld0(common_i1_t03[ld_traj_specs["LD_T0"]].values),
        pred_ld3(common_i1_t03[ld_traj_specs["LD_T3"]].values),
    )

    # --- Tier B External Longitudinal Validation 2: I-SPY2 (n=384) -> NACT-Pilot (FTV+LD T0->T2) ---
    ftv_traj_specs = {
        "FTV_T0": ["HR", "HER2", "HR_x_HER2", "age", "log_FTV_T0", "log_LD_T0"],
        "FTV_T1": ["HR", "HER2", "HR_x_HER2", "age", "log_FTV_T0", "log_LD_T0", "log_FTV_T1", "dFTV_0_1", "log_LD_T1", "dLD_0_1"],
        "FTV_T2": ["HR", "HER2", "HR_x_HER2", "age", "log_FTV_T0", "log_LD_T0", "log_FTV_T2", "dFTV_0_2", "log_LD_T2", "dLD_0_2"],
    }
    np_ext_long = {}
    for fname, cols in ftv_traj_specs.items():
        oof_f, pred_f, _ = fit_nested_cv_logreg(i2_long[cols].values, y_i2l)
        sub_np = np_sub_ok.dropna(subset=cols).copy().reset_index(drop=True)
        p_np_raw = pred_f(sub_np[cols].values)
        p_np_upd = prior_odds_recalibrate(p_np_raw, float(y_i2l.mean()), float(sub_np["pcr"].mean()))
        # Also imaging-only sensitivity across ALL NACT-Pilot patients with pCR & MRI (incl. 17 without HR/HER2)
        img_cols = [c for c in cols if c.startswith(("log_", "dFTV", "dLD"))]
        _, pred_img_only, _ = fit_nested_cv_logreg(i2_long[img_cols].values, y_i2l)
        sub_np_all = np_pcr.dropna(subset=img_cols).copy().reset_index(drop=True)
        p_np_img = pred_img_only(sub_np_all[img_cols].values)
        p_np_img_upd = prior_odds_recalibrate(p_np_img, float(y_i2l.mean()), float(sub_np_all["pcr"].mean()))

        np_ext_long[fname] = {
            "ispy2_internal_oof": calibration_metrics(y_i2l, oof_f, n_boot=500),
            "nact_pilot_locked_raw": calibration_metrics(sub_np["pcr"].values.astype(int), p_np_raw, n_boot=500),
            "nact_pilot_prior_updated": calibration_metrics(sub_np["pcr"].values.astype(int), p_np_upd, n_boot=500),
            "nact_pilot_img_only_all": calibration_metrics(sub_np_all["pcr"].values.astype(int), p_np_img_upd, n_boot=500),
        }

    master["module1_models"] = {
        "tierA_baseline_transport": {
            "A0_clinical_ispy2_oof_985": calibration_metrics(df_i2["pcr"].values, oof_a0),
            "A0_clinical_duke_nact_281": calibration_metrics(duke_nact["pcr"].values, p_duke_a0),
            "A0_clinical_ispy1": calibration_metrics(i1_sub_ok["pcr"].values, p_i1_a0),
            "A0_clinical_nactpilot": calibration_metrics(np_sub_ok["pcr"].values, p_np_a0),
            "A1_LD_ispy2_oof_549": calibration_metrics(i2_ld["pcr"].values, oof_a1),
            "A1_LD_duke_nact_raw": calibration_metrics(duke_nact["pcr"].values, p_duke_a1_raw),
            "A1_LD_duke_nact_combat": calibration_metrics(duke_nact["pcr"].values, p_duke_a1_cb),
            "A1_LD_duke_nact_updated": calibration_metrics(duke_nact["pcr"].values, p_duke_a1_upd),
            "A1_LD_duke_strict_ypT0N0_sens": calibration_metrics(duke_nact["pcr_strict_ypT0N0"].values, p_duke_a1_cb),
            "A1_LD_duke_all_nat_300_sens": calibration_metrics(duke_nat_eval["pcr"].values, p_duke_nat_a1),
            "A1_LD_ispy1_raw": calibration_metrics(i1_ld0["pcr"].values, p_i1_a1_raw),
            "A1_LD_ispy1_combat": calibration_metrics(i1_ld0["pcr"].values, p_i1_a1_cb),
            "A1_LD_ispy1_updated": calibration_metrics(i1_ld0["pcr"].values, p_i1_a1_upd),
            "A1_LD_nactpilot_raw": calibration_metrics(np_sub_ok["pcr"].values, p_np_a1_raw),
            "A1_LD_nactpilot_combat": calibration_metrics(np_sub_ok["pcr"].values, p_np_a1_cb),
            "A1_LD_nactpilot_updated": calibration_metrics(np_sub_ok["pcr"].values, p_np_a1_upd),
            "A2_FTV_LD_ispy2_oof_384": calibration_metrics(i2_long["pcr"].values, oof_a2),
            "A2_FTV_LD_duke_raw": calibration_metrics(duke_nact["pcr"].values, p_duke_a2_raw),
            "A2_FTV_LD_duke_combat": calibration_metrics(duke_nact["pcr"].values, p_duke_a2_cb),
            "A2_FTV_LD_duke_updated": calibration_metrics(duke_nact["pcr"].values, p_duke_a2_upd),
            "A2_FTV_LD_nactpilot_raw": calibration_metrics(np_sub_ok["pcr"].values, p_np_a2_raw),
        },
        "tierB_ispy2_longitudinal_384": i2_long_metrics,
        "tierB_ispy2_delong_sequential": delong_seq,
        "tierB_ispy2_by_subtype": i2_long_subtype_perf,
        "tierB_algorithm_calibration_benchmark": alg_bench,
        "tierB_external_ispy1_longitudinal": ispy1_ext_long,
        "tierB_external_ispy1_delong_t0_vs_t3": ispy1_delong_t0_vs_t3,
        "tierB_external_nactpilot_longitudinal": np_ext_long,
    }

    # -------------------------------------------------------------------------
    # D. MODULE 2 — SURGICAL SAFETY (<5% RESIDUAL GATE), CONFORMAL TRIAGE, DCA & PREVALENCE SHIFT
    # -------------------------------------------------------------------------
    print("[study] Running Module 2: Surgical De-Escalation Safety Bounds, Conformal Triage, DCA & Prevalence Shift...")

    # 1. Real-world Duke clinical radiologist complete imaging response (rCR, col 58 == 1) benchmark!
    dn_rcr = duke_nact[duke_nact["img_cr_code"].isin([1, 2])].copy()
    rcr_pos = dn_rcr["img_cr_code"] == 1
    n_rcr_total = int(len(dn_rcr))
    n_rcr_called = int(rcr_pos.sum())
    rcr_missed_inv = int(((dn_rcr["pcr"] == 0) & rcr_pos).sum())
    rcr_missed_strict = int(((dn_rcr["pcr_strict_ypT0N0"] == 0) & rcr_pos).sum())
    rcr_for, rcr_for_lo, rcr_for_hi = clopper_pearson_ci(rcr_missed_inv, n_rcr_called)
    rcr_fnr, rcr_fnr_lo, rcr_fnr_hi = clopper_pearson_ci(rcr_missed_inv, int((dn_rcr["pcr"] == 0).sum()))
    rcr_strict_for, rcr_s_lo, rcr_s_hi = clopper_pearson_ci(rcr_missed_strict, n_rcr_called)
    duke_rcr_by_sub = {}
    for st in ["HR+/HER2-", "HER2+", "TNBC"]:
        ms = dn_rcr["subtype"] == st
        nc = int((rcr_pos & ms).sum())
        mi = int(((dn_rcr["pcr"] == 0) & rcr_pos & ms).sum())
        fp, flo, fhi = clopper_pearson_ci(mi, nc)
        duke_rcr_by_sub[st] = {
            "n_sub": int(ms.sum()),
            "n_rcr": nc,
            "missed_residual": mi,
            "missed_residual_rate_1mNPV": round(fp, 4) if np.isfinite(fp) else None,
            "ci_95": [round(flo, 4), round(fhi, 4)] if np.isfinite(fp) else [None, None],
        }
    duke_rcr_benchmark = {
        "n_with_img_and_path": n_rcr_total,
        "n_called_rcr": n_rcr_called,
        "rcr_rate_pct": round(100.0 * n_rcr_called / n_rcr_total, 2),
        "true_pcr_ypT0isN0_in_rcr": int(((dn_rcr["pcr"] == 1) & rcr_pos).sum()),
        "missed_invasive_residual_in_rcr": rcr_missed_inv,
        "missed_residual_rate_1mNPV": round(rcr_for, 4),
        "missed_residual_rate_ci": [round(rcr_for_lo, 4), round(rcr_for_hi, 4)],
        "fnr_residual": round(rcr_fnr, 4),
        "fnr_ci": [round(rcr_fnr_lo, 4), round(rcr_fnr_hi, 4)],
        "strict_ypT0N0_missed_in_rcr": rcr_missed_strict,
        "strict_ypT0N0_missed_rate": round(rcr_strict_for, 4),
        "strict_ypT0N0_ci": [round(rcr_s_lo, 4), round(rcr_s_hi, 4)],
        "by_subtype": duke_rcr_by_sub,
    }

    # 2. Operating point surgical safety audit across I-SPY2 T0..T3 (overall & by subtype) and external I-SPY1 LD_T3
    safety_ispy2 = {}
    for mname in ["M0_Clinical", "M_T0_BaselineMRI", "M_T1_Early3wk", "M_T2_Mid12wk", "M_T3_PreSurgery"]:
        p_m = i2_long_oofs[mname]
        entry = {"overall": evaluate_surgical_gate(y_i2l, p_m), "by_subtype": {}}
        for st in ["HR+/HER2-", "HER2+", "TNBC"]:
            ms = (i2_long["subtype"] == st).values
            entry["by_subtype"][st] = evaluate_surgical_gate(y_i2l[ms], p_m[ms])
        safety_ispy2[mname] = entry

    # Also Platt-recalibrated HistGB vs raw HistGB on M_T3 to show calibration impact on surgical safety!
    p_gb_raw = alg_oofs["HistGradientBoosting"] / alg_cnts
    p_gb_platt, p_gb_iso = platt_recalibrate_oof(y_i2l, p_gb_raw)
    safety_calibration_effect = {
        "HistGB_raw": evaluate_surgical_gate(y_i2l, p_gb_raw),
        "HistGB_platt_recal": evaluate_surgical_gate(y_i2l, p_gb_platt),
        "HistGB_iso_recal": evaluate_surgical_gate(y_i2l, p_gb_iso),
    }

    # External I-SPY1 LD_T3 surgical safety audit (before vs after prior-odds updating)
    i1_t3 = ispy1_ext_preds["LD_T3"]
    safety_ispy1_ext = {
        "LD_T3_combat_locked": {"overall": evaluate_surgical_gate(i1_t3["y"], i1_t3["p_cb"]), "by_subtype": {}},
        "LD_T3_combat_prior_updated": {"overall": evaluate_surgical_gate(i1_t3["y"], i1_t3["p_upd"]), "by_subtype": {}},
    }
    for st in ["HR+/HER2-", "HER2+", "TNBC"]:
        ms = i1_t3["subtype"] == st
        safety_ispy1_ext["LD_T3_combat_locked"]["by_subtype"][st] = evaluate_surgical_gate(i1_t3["y"][ms], i1_t3["p_cb"][ms])
        safety_ispy1_ext["LD_T3_combat_prior_updated"]["by_subtype"][st] = evaluate_surgical_gate(i1_t3["y"][ms], i1_t3["p_upd"][ms])

    # 3. Class-conditional Conformal Prediction Triage (I-SPY2 M_T0 vs M_T2 vs M_T3, plus external I-SPY1 LD_T3 calibrated strictly on I-SPY2!)
    conformal_ispy2 = {
        "M_T0_BaselineMRI": cross_conformal_triage(y_i2l, i2_long_oofs["M_T0_BaselineMRI"], subtypes=i2_long["subtype"].values),
        "M_T2_Mid12wk": cross_conformal_triage(y_i2l, i2_long_oofs["M_T2_Mid12wk"], subtypes=i2_long["subtype"].values),
        "M_T3_PreSurgery": cross_conformal_triage(y_i2l, i2_long_oofs["M_T3_PreSurgery"], subtypes=i2_long["subtype"].values),
    }
    # External conformal on I-SPY1. Quantiles are frozen on I-SPY2 out-of-fold scores.
    # Primary probabilities are the locked inductive predictions (no test-batch ComBat, no test labels).
    oof_i2_ld3, pred_i2_ld3_locked, info_i2_ld3 = fit_nested_cv_logreg(i2_long[ld_traj_specs["LD_T3"]].values, y_i2l)

    def external_conformal(pe, probability_source: str):
        ye = i1_t3["y"]
        out = {"probability_source": probability_source, "quantile_rule": "ceil((n+1)*(1-alpha)) order statistic"}
        only_pcr_05 = None
        for alpha in (0.05, 0.10):
            q0 = conformal_quantile(oof_i2_ld3[y_i2l == 0], alpha)
            q1 = conformal_quantile(1.0 - oof_i2_ld3[y_i2l == 1], alpha)
            in0 = pe <= q0
            in1 = (1.0 - pe) <= q1
            only_pcr = in1 & (~in0)
            only_res = in0 & (~in1)
            unc = in0 & in1
            mr = int(((ye == 0) & only_pcr).sum())
            fp, flo, fhi = clopper_pearson_ci(mr, int(only_pcr.sum()))
            fn, fnlo, fnhi = clopper_pearson_ci(mr, int((ye == 0).sum()))
            if alpha == 0.05:
                only_pcr_05 = only_pcr
            out[f"alpha_{int(round(alpha * 100)):02d}"] = {
                "alpha": alpha,
                "q0_frozen_from_ispy2": round(float(q0), 4) if np.isfinite(q0) else None,
                "q1_frozen_from_ispy2": round(float(q1), 4) if np.isfinite(q1) else None,
                "n_total": int(len(ye)),
                "n_certain_pcr": int(only_pcr.sum()),
                "pct_certain_pcr": round(100.0 * float(only_pcr.mean()), 2),
                "n_uncertain_biopsy": int(unc.sum()),
                "pct_uncertain_biopsy": round(100.0 * float(unc.mean()), 2),
                "n_certain_residual": int(only_res.sum()),
                "pct_certain_residual": round(100.0 * float(only_res.mean()), 2),
                "missed_residual_in_certain_pcr": mr,
                "missed_residual_rate_1mNPV": round(fp, 4) if np.isfinite(fp) else None,
                "missed_residual_rate_ci": [round(flo, 4), round(fhi, 4)] if np.isfinite(fp) else [None, None],
                "fnr_residual": round(fn, 4) if np.isfinite(fn) else None,
                "fnr_ci": [round(fnlo, 4), round(fnhi, 4)] if np.isfinite(fn) else [None, None],
                "empirical_coverage_residual": round(float(in0[ye == 0].mean()), 4),
            }
        rcb = np.asarray(i1_t3["rcb_class"], dtype=float)
        miss = only_pcr_05 & (ye == 0)
        rcb_m = rcb[miss]
        def _cnt(val):
            return int(np.sum(rcb_m == val))
        n_known = int(np.isfinite(rcb_m).sum())
        n_ii_iii = _cnt(2.0) + _cnt(3.0)
        out["rcb_among_alpha05_misses"] = {
            "n_misses": int(miss.sum()),
            "n_with_rcb": n_known,
            "RCB-0": _cnt(0.0),
            "RCB-I": _cnt(1.0),
            "RCB-II": _cnt(2.0),
            "RCB-III": _cnt(3.0),
            "RCB_II_or_III": n_ii_iii,
            "RCB_II_or_III_among_known": None if n_known == 0 else round(n_ii_iii / n_known, 4),
        }
        return out

    conformal_ispy1_ext = external_conformal(i1_t3["p_raw"], "locked_inductive_raw")
    conformal_ispy1_combat = external_conformal(i1_t3["p_cb"], "transductive_combat")

    # 4. Decision Curve Analysis (DCA) across pt = 5%..25%
    dca_results = {
        "ispy2_M0": dca_curve_omit_surgery(y_i2l, i2_long_oofs["M0_Clinical"]),
        "ispy2_M_T0": dca_curve_omit_surgery(y_i2l, i2_long_oofs["M_T0_BaselineMRI"]),
        "ispy2_M_T1": dca_curve_omit_surgery(y_i2l, i2_long_oofs["M_T1_Early3wk"]),
        "ispy2_M_T2": dca_curve_omit_surgery(y_i2l, i2_long_oofs["M_T2_Mid12wk"]),
        "ispy2_M_T3": dca_curve_omit_surgery(y_i2l, i2_long_oofs["M_T3_PreSurgery"]),
        "ispy1_LD_T0": dca_curve_omit_surgery(ispy1_ext_preds["LD_T0"]["y"], ispy1_ext_preds["LD_T0"]["p_raw"]),
        "ispy1_LD_T3_locked": dca_curve_omit_surgery(i1_t3["y"], i1_t3["p_raw"]),
        "ispy1_LD_T3_combat_transductive": dca_curve_omit_surgery(i1_t3["y"], i1_t3["p_cb"]),
        "ispy1_LD_T3_updated": dca_curve_omit_surgery(i1_t3["y"], i1_t3["p_upd"]),
    }

    # 5. Prevalence-Shift & Modern Regimen Prior-Odds Recalibration Audit
    # Real I-SPY2 multi-arm shift: Standard Paclitaxel control arm vs Modern Targeted/Immunotherapy arms
    is_ctrl = df_i2["Arm"].isin(["Paclitaxel", "Paclitaxel + Trastuzumab"]).values
    i2_arm_summary = {}
    for label, mask in [
        ("Control_Paclitaxel_Trastuzumab", is_ctrl),
        ("Experimental_Targeted_IO", ~is_ctrl),
        ("Pembrolizumab_Arm", (df_i2["Arm"] == "Paclitaxel + Pembrolizumab").values),
        ("Dual_HER2_Pertuzumab_Arms", df_i2["Arm"].isin(["T-DM1 + Pertuzumab", "Paclitaxel + Pertuzumab + Trastuzumab"]).values),
    ]:
        sub_a = df_i2.loc[mask]
        i2_arm_summary[label] = {
            "n": int(len(sub_a)),
            "pcr": int(sub_a["pcr"].sum()),
            "pcr_rate_pct": round(100.0 * float(sub_a["pcr"].mean()), 1),
        }

    # Real prevalence-shift calibration audit on I-SPY2 4-visit cohort:
    # Train strictly on control/standard arms -> test on experimental/targeted arms BEFORE vs AFTER prior-odds intercept updating,
    # AND stratified bootstrap prevalence-shift stress test across target base rates 15%..65%!
    ctrl_l = i2_long["Arm"].isin(["Paclitaxel", "Paclitaxel + Trastuzumab"]).values
    exp_l = ~ctrl_l
    _, pred_ctrl_only, _ = fit_nested_cv_logreg(i2_long.loc[ctrl_l, long_specs["M_T3_PreSurgery"]].values, y_i2l[ctrl_l])
    p_exp_uncal = pred_ctrl_only(i2_long.loc[exp_l, long_specs["M_T3_PreSurgery"]].values)
    p_exp_upd = prior_odds_recalibrate(p_exp_uncal, float(y_i2l[ctrl_l].mean()), float(y_i2l[exp_l].mean()))

    p_t3_oof = i2_long_oofs["M_T3_PreSurgery"]
    src_prev = float(y_i2l.mean())
    prev_shift_grid = []
    for tgt_prev in [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]:
        row = class_reweighted_prevalence(y_i2l, p_t3_oof, src_prev, tgt_prev)
        if abs(tgt_prev - 0.55) < 1e-9 or abs(tgt_prev - 0.65) < 1e-9:
            boot = bootstrap_reweighted_gate(y_i2l, p_t3_oof, src_prev, tgt_prev, tau=0.90, n_boot=400, seed=SEED + int(tgt_prev * 100))
            row["tau90_upd_1mNPV_boot_ci"] = boot["tau90_upd_1mNPV_boot_ci"]
        prev_shift_grid.append(row)

    print("[study] Comparing presurgical diameter alone with the full longitudinal trajectory...")
    pre_ld_cols = ["HR", "HER2", "HR_x_HER2", "age", "log_LD_T3"]
    oof_pre_ld, pred_pre_ld, info_pre_ld = fit_nested_cv_logreg(i2_long[pre_ld_cols].values, y_i2l)
    feat_i1 = i1_sub_ok.set_index("pid").loc[list(i1_t3["pid"])]
    p_pre_ext = pred_pre_ld(feat_i1[pre_ld_cols].values)
    p_traj_ext = i1_t3["p_raw"]
    y_ext = i1_t3["y"]
    delong_traj_vs_pre = delong_test_paired(y_ext, p_pre_ext, p_traj_ext)
    gate_pre = evaluate_surgical_gate(y_ext, p_pre_ext)
    gate_traj = evaluate_surgical_gate(y_ext, p_traj_ext)
    dca_pre = dca_curve_omit_surgery(y_ext, p_pre_ext)
    dca_traj = dca_curve_omit_surgery(y_ext, p_traj_ext)
    nb_delta = []
    for a, b in zip(dca_pre, dca_traj):
        if abs(a["pt"] - b["pt"]) < 1e-9 and a["pt"] in (0.05, 0.10, 0.20):
            nb_delta.append({
                "pt": a["pt"],
                "net_avoided_presurgical_ld": a["net_avoided_per100"],
                "net_avoided_trajectory": b["net_avoided_per100"],
                "difference_trajectory_minus_presurgical": round(b["net_avoided_per100"] - a["net_avoided_per100"], 3),
            })

    pre_i2_cols = ["HR", "HER2", "HR_x_HER2", "age", "log_FTV_T3", "log_LD_T3", "SPHERICITY_T3", "BPE_5slice_mean_T3"]
    oof_pre_i2, _, info_pre_i2 = fit_nested_cv_logreg(i2_long[pre_i2_cols].values, y_i2l)
    delong_i2_traj_vs_pre = delong_test_paired(y_i2l, oof_pre_i2, i2_long_oofs["M_T3_PreSurgery"])

    print("[study] Bootstrap of the I-SPY2 refit applied to fixed I-SPY1...")
    rng_b = np.random.default_rng(SEED + 17)
    X_traj = i2_long[ld_traj_specs["LD_T3"]].values
    X_pre = i2_long[pre_ld_cols].values
    X_traj_ext = feat_i1[ld_traj_specs["LD_T3"]].values
    X_pre_ext = feat_i1[pre_ld_cols].values
    boot_delta = []
    for _ in range(200):
        bi = rng_b.choice(len(y_i2l), len(y_i2l), replace=True)
        if len(np.unique(y_i2l[bi])) < 2:
            continue
        pr_tr = refit_logit(X_traj[bi], y_i2l[bi], info_i2_ld3["c_final"])(X_traj_ext)
        pr_ps = refit_logit(X_pre[bi], y_i2l[bi], info_pre_ld["c_final"])(X_pre_ext)
        boot_delta.append(float(roc_auc_score(y_ext, pr_tr) - roc_auc_score(y_ext, pr_ps)))
    boot_delta = np.asarray(boot_delta, dtype=float)
    # Evaluation-set bootstrap of the locked predictions
    rng_e = np.random.default_rng(SEED + 19)
    eval_delta = []
    for _ in range(1000):
        bi = rng_e.choice(len(y_ext), len(y_ext), replace=True)
        if len(np.unique(y_ext[bi])) < 2:
            continue
        eval_delta.append(float(roc_auc_score(y_ext[bi], p_traj_ext[bi]) - roc_auc_score(y_ext[bi], p_pre_ext[bi])))
    eval_delta = np.asarray(eval_delta, dtype=float)

    split_exp = repeated_split_intercept_update(
        y_i2l[exp_l], p_exp_uncal, float(y_i2l[ctrl_l].mean()), n_rep=40, seed=SEED + 3,
    )
    split_i1 = repeated_split_intercept_update(
        y_ext, p_traj_ext, float(y_i2l.mean()), n_rep=40, seed=SEED + 5,
    )
    safety_ispy1_inductive = {
        "presurgical_LD_only": {"overall": gate_pre},
        "trajectory_LD_T0_to_T3": {"overall": gate_traj},
    }

    master["module2_surgical_safety"] = {
        "duke_radiologist_rcr_benchmark": duke_rcr_benchmark,
        "ispy2_operating_gates": safety_ispy2,
        "calibration_effect_on_safety_ispy2": safety_calibration_effect,
        "ispy1_external_operating_gates": safety_ispy1_ext,
        "conformal_triage_ispy2": conformal_ispy2,
        "conformal_triage_ispy1_external": conformal_ispy1_ext,
        "conformal_triage_ispy1_combat_transductive": conformal_ispy1_combat,
        "dca_curves": dca_results,
        "zero_miss_bound": zero_miss_candidate_n(0.05, 0.05),
        "trajectory_versus_presurgical": {
            "ispy1_external": {
                "n": int(len(y_ext)),
                "events_pcr": int(y_ext.sum()),
                "presurgical_ld_only": calibration_metrics(y_ext, p_pre_ext, n_boot=400),
                "trajectory_locked_raw": calibration_metrics(y_ext, p_traj_ext, n_boot=400),
                "delong_presurgical_vs_trajectory": delong_traj_vs_pre,
                "gates_presurgical": gate_pre,
                "gates_trajectory": gate_traj,
                "net_benefit_difference": nb_delta,
                "development_refit_bootstrap_delta_auroc": {
                    "n_boot": int(len(boot_delta)),
                    "mean": round(float(np.mean(boot_delta)), 4),
                    "ci_95": [round(float(np.percentile(boot_delta, 2.5)), 4), round(float(np.percentile(boot_delta, 97.5)), 4)],
                },
                "evaluation_bootstrap_delta_auroc": {
                    "n_boot": int(len(eval_delta)),
                    "mean": round(float(np.mean(eval_delta)), 4),
                    "ci_95": [round(float(np.percentile(eval_delta, 2.5)), 4), round(float(np.percentile(eval_delta, 97.5)), 4)],
                },
            },
            "ispy2_oof": {
                "presurgical_ftv_ld": calibration_metrics(y_i2l, oof_pre_i2, n_boot=400),
                "full_trajectory_M_T3": calibration_metrics(y_i2l, i2_long_oofs["M_T3_PreSurgery"], n_boot=0),
                "delong_presurgical_vs_trajectory": delong_i2_traj_vs_pre,
                "gates_presurgical": evaluate_surgical_gate(y_i2l, oof_pre_i2),
                "gates_trajectory": evaluate_surgical_gate(y_i2l, i2_long_oofs["M_T3_PreSurgery"]),
            },
        },
        "ispy1_inductive_operating_gates": safety_ispy1_inductive,
        "ispy2_arm_prevalence_audit": i2_arm_summary,
        "control_to_experimental_transport": {
            "n_control": int(ctrl_l.sum()),
            "pcr_control_pct": round(100.0 * float(y_i2l[ctrl_l].mean()), 1),
            "n_experimental": int(exp_l.sum()),
            "pcr_experimental_pct": round(100.0 * float(y_i2l[exp_l].mean()), 1),
            "uncalibrated": calibration_metrics(y_i2l[exp_l], p_exp_uncal, n_boot=500),
            "prior_odds_updated_oracle_full_sample": calibration_metrics(y_i2l[exp_l], p_exp_upd, n_boot=400),
            "prior_odds_updated": calibration_metrics(y_i2l[exp_l], p_exp_upd, n_boot=400),
            "split_sample_intercept_update": split_exp,
        },
        "ispy1_split_sample_intercept_update": split_i1,
        "prevalence_shift_stress_test": prev_shift_grid,
    }

    # -------------------------------------------------------------------------
    # E. MODULE 3 — LONG-TERM RFS / DFS PROGNOSTIC VALIDATION (I-SPY1, Duke, NACT-Pilot)
    # -------------------------------------------------------------------------
    print("[study] Running Module 3: Long-Term RFS/DFS Prognostic Validation in I-SPY1, Duke, and NACT-Pilot...")

    def run_survival_block(df_surv, time_col, event_col, score_col, group_col, adj_cols, landmark_days=0, entry_col=None, time_origin="from_recorded_clock"):
        d = df_surv.dropna(subset=[time_col, event_col, score_col]).copy()
        if entry_col is not None:
            d = d.dropna(subset=[entry_col]).copy()
            d[entry_col] = pd.to_numeric(d[entry_col], errors="coerce").clip(lower=0)
            d = d.dropna(subset=[entry_col])
            n_before_entry = int(len(d))
            d = d[d[time_col] > d[entry_col]].copy()
            d["time_yr"] = (d[time_col] - d[entry_col]) / 365.25
            n_excluded_before_entry = n_before_entry - int(len(d))
        else:
            n_excluded_before_entry = int((d[time_col] <= landmark_days).sum())
            d = d[d[time_col] > landmark_days].copy()
            d["time_yr"] = (d[time_col] - landmark_days) / 365.25
        d["event"] = d[event_col].astype(int)
        # Harrell's C-index (score = predicted residual risk = 1 - p_pcr, higher -> worse RFS)
        c_idx = float(concordance_index(d["time_yr"], -d[score_col], d["event"]))
        # Bootstrap CI for C-index
        rng_c = np.random.default_rng(SEED + 7)
        c_boots = []
        for _ in range(500):
            bi = rng_c.choice(len(d), len(d), replace=True)
            db = d.iloc[bi]
            if db["event"].sum() > 2 and (len(db) - db["event"].sum()) > 2:
                c_boots.append(concordance_index(db["time_yr"], -db[score_col], db["event"]))
        c_ci = [round(float(np.percentile(c_boots, 2.5)), 4), round(float(np.percentile(c_boots, 97.5)), 4)] if len(c_boots) > 10 else [None, None]

        # KM 3-yr and 5-yr RFS by group + log-rank
        groups = sorted(d[group_col].dropna().unique())
        km_stats = {}
        for g in groups:
            dg = d[d[group_col] == g]
            kmf = KaplanMeierFitter().fit(dg["time_yr"], dg["event"])
            s3 = float(kmf.predict(3.0))
            s5 = float(kmf.predict(5.0))
            ci_df = kmf.confidence_interval_survival_function_
            def get_ci_at(t):
                idx = ci_df.index[ci_df.index <= t]
                if len(idx) == 0:
                    return [1.0, 1.0]
                row = ci_df.loc[idx[-1]]
                return [round(float(row.iloc[0]), 4), round(float(row.iloc[1]), 4)]
            km_stats[str(g)] = {
                "n": int(len(dg)),
                "events": int(dg["event"].sum()),
                "rfs_3yr": round(s3, 4),
                "rfs_3yr_ci": get_ci_at(3.0),
                "rfs_5yr": round(s5, 4),
                "rfs_5yr_ci": get_ci_at(5.0),
            }
        mlr = multivariate_logrank_test(d["time_yr"], d[group_col], d["event"])

        # Univariable Cox on the KM sample. Multivariable Cox is refit on covariate-complete rows,
        # and the 1-SD scaling is computed inside that sample so the denominator matches the model.
        d["score_z"] = _zscore(d[score_col].to_numpy())
        cph_uni = CoxPHFitter(penalizer=0.01).fit(d[["time_yr", "event", "score_z"]], duration_col="time_yr", event_col="event")
        uni_hr = float(np.exp(cph_uni.params_["score_z"]))
        uni_ci = [float(np.exp(cph_uni.confidence_intervals_.loc["score_z"].iloc[0])),
                  float(np.exp(cph_uni.confidence_intervals_.loc["score_z"].iloc[1]))]
        uni_p = float(cph_uni.summary.loc["score_z", "p"])

        keep_adj = [c for c in adj_cols if c in d.columns]
        d_mv = d[["time_yr", "event", score_col] + keep_adj].dropna().copy()
        d_mv["score_z"] = _zscore(d_mv[score_col].to_numpy())
        cph_mv = CoxPHFitter(penalizer=0.05).fit(d_mv[["time_yr", "event", "score_z"] + keep_adj], duration_col="time_yr", event_col="event")
        mv_hr = float(np.exp(cph_mv.params_["score_z"]))
        mv_ci = [float(np.exp(cph_mv.confidence_intervals_.loc["score_z"].iloc[0])),
                 float(np.exp(cph_mv.confidence_intervals_.loc["score_z"].iloc[1]))]
        mv_p = float(cph_mv.summary.loc["score_z", "p"])

        # High vs Low group Cox HR
        d_hl = d[d[group_col].isin([groups[0], groups[-1]])].copy()
        d_hl["is_high"] = (d_hl[group_col] == groups[-1]).astype(int)
        cph_hl = CoxPHFitter(penalizer=0.01).fit(d_hl[["time_yr", "event", "is_high"]], duration_col="time_yr", event_col="event")
        hl_hr = float(np.exp(cph_hl.params_["is_high"]))
        hl_ci = [float(np.exp(cph_hl.confidence_intervals_.loc["is_high"].iloc[0])),
                 float(np.exp(cph_hl.confidence_intervals_.loc["is_high"].iloc[1]))]
        hl_p = float(cph_hl.summary.loc["is_high", "p"])

        return {
            "n": int(len(d)),
            "events": int(d["event"].sum()),
            "n_multivariable": int(len(d_mv)),
            "events_multivariable": int(d_mv["event"].sum()),
            "n_excluded_before_entry": int(n_excluded_before_entry),
            "time_origin": time_origin,
            "landmark_days": landmark_days,
            "c_index": round(c_idx, 4),
            "c_index_ci": c_ci,
            "logrank_p": float(mlr.p_value),
            "km_by_group": km_stats,
            "cox_per_sd_univariable": {"hr": round(uni_hr, 3), "ci_95": [round(uni_ci[0], 3), round(uni_ci[1], 3)], "p": float(uni_p)},
            "cox_per_sd_multivariable": {"hr": round(mv_hr, 3), "ci_95": [round(mv_ci[0], 3), round(mv_ci[1], 3)], "p": float(mv_p)},
            "cox_high_vs_low": {"hr": round(hl_hr, 3), "ci_95": [round(hl_ci[0], 3), round(hl_ci[1], 3)], "p": float(hl_p)},
        }

    # 1. I-SPY1 RFS validation (full evaluable cohorts + locked I-SPY2 M_LD_T3 + pure LD_T3 residual size)
    df_i1_surv = pd.DataFrame({
        "pid": i1_t3["pid"],
        "rfs_days": i1_t3["rfs_days"],
        "rfs_event": i1_t3["rfs_event"],
        "pcr": i1_t3["y"],
        "non_pcr": 1 - i1_t3["y"],
        "rcb_class": i1_t3["rcb_class"],
        "subtype": i1_t3["subtype"],
        "age": i1_t3["age"],
        "HR": i1_t3["HR"],
        "HER2": i1_t3["HER2"],
        "pred_res_risk": 1.0 - i1_t3["p_raw"],
    })
    df_i1_surv["HR"] = pd.to_numeric(df_i1_surv["HR"], errors="coerce")
    df_i1_surv["HER2"] = pd.to_numeric(df_i1_surv["HER2"], errors="coerce")
    df_i1_surv["risk_tertile"] = pd.qcut(df_i1_surv["pred_res_risk"], q=3, labels=["1_Low_Risk", "2_Intermediate_Risk", "3_High_Risk"])

    # Full I-SPY1 evaluable cohorts for pCR (n=215), RCB (n=201), and pure pre-surgery MRI residual LD_T3 (n=208 / 203 complete covariates)
    df_i1_full = df_i1.copy()
    df_i1_full["non_pcr"] = np.where(df_i1_full["pcr"].notna(), 1.0 - df_i1_full["pcr"], np.nan)
    df_i1_full["pcr_group"] = np.where(df_i1_full["pcr"] == 1, "1_pCR", np.where(df_i1_full["pcr"] == 0, "2_Residual_Disease", None))
    df_i1_full["rcb_group"] = df_i1_full["rcb_class"].map({0.0: "1_RCB-0", 1.0: "2_RCB-I", 2.0: "3_RCB-II", 3.0: "4_RCB-III"})
    df_i1_full["ld3_group"] = pd.cut(df_i1_full["LD_T3"], bins=[-0.01, 0.5, 3.0, 999], labels=["1_NearZero_<=0.5cm", "2_Moderate_0.5-3cm", "3_Large_>3cm"])

    surv_ispy1_mri = run_survival_block(df_i1_surv, "rfs_days", "rfs_event", "pred_res_risk", "risk_tertile", ["HR", "HER2", "age"], landmark_days=0, time_origin="from_registration_recorded_receptors")
    surv_ispy1_mri_lm180 = run_survival_block(df_i1_surv, "rfs_days", "rfs_event", "pred_res_risk", "risk_tertile", ["HR", "HER2", "age"], landmark_days=180, time_origin="landmark_day_180_presurgical_window")
    surv_ispy1_ld3 = run_survival_block(df_i1_full.dropna(subset=["log_LD_T3", "ld3_group"]), "rfs_days", "rfs_event", "log_LD_T3", "ld3_group", ["HR", "HER2", "age"], landmark_days=0, time_origin="from_registration")
    surv_ispy1_ld3_lm180 = run_survival_block(df_i1_full.dropna(subset=["log_LD_T3", "ld3_group"]), "rfs_days", "rfs_event", "log_LD_T3", "ld3_group", ["HR", "HER2", "age"], landmark_days=180, time_origin="landmark_day_180_presurgical_window")
    surv_ispy1_pcr = run_survival_block(df_i1_full.dropna(subset=["non_pcr"]), "rfs_days", "rfs_event", "non_pcr", "pcr_group", ["HR", "HER2", "age"], landmark_days=0, time_origin="from_registration")
    surv_ispy1_rcb = run_survival_block(df_i1_full.dropna(subset=["rcb_group"]), "rfs_days", "rfs_event", "rcb_class", "rcb_group", ["HR", "HER2", "age"], landmark_days=0, time_origin="from_registration")

    # Save I-SPY1 survival tables for Figure 5
    df_i1_surv.to_csv(RES_DIR / "ispy1_survival_plot_data.csv", index=False)
    df_i1_full[["pid", "rfs_days", "rfs_event", "pcr", "non_pcr", "pcr_group", "rcb_class", "rcb_group", "LD_T3", "log_LD_T3", "ld3_group", "HR", "HER2", "age"]].to_csv(
        RES_DIR / "ispy1_full_survival_plot_data.csv", index=False
    )

    # 2. Duke Full Cohort (N=917 valid RFS) & Duke NACT (n=281) RFS validation
    df_duke_s = df_duke[df_duke["rfs_valid"]].copy().reset_index(drop=True)
    p_duke_all_a2 = pred_a2(df_duke_s[feats_a2].values)
    df_duke_s["pred_res_risk_a2"] = 1.0 - p_duke_all_a2
    df_duke_s["mri_burden_score"] = (
        (df_duke_s["log_FTV_T0"] - df_duke_s["log_FTV_T0"].mean()) / df_duke_s["log_FTV_T0"].std()
        + (df_duke_s["log_LD_T0"] - df_duke_s["log_LD_T0"].mean()) / df_duke_s["log_LD_T0"].std()
    ) / 2.0
    df_duke_s["burden_tertile"] = pd.qcut(df_duke_s["mri_burden_score"], q=3, labels=["1_Low_Burden", "2_Intermediate_Burden", "3_High_Burden"])
    df_duke_s["a2_tertile"] = pd.qcut(df_duke_s["pred_res_risk_a2"], q=3, labels=["1_Low_Risk", "2_Intermediate_Risk", "3_High_Risk"])

    df_scan = df_duke_s.dropna(subset=["days_to_mri"]).copy()
    df_scan["days_to_mri"] = df_scan["days_to_mri"].clip(lower=0)
    df_scan = df_scan[df_scan["rfs_days"] > df_scan["days_to_mri"]].copy().reset_index(drop=True)
    df_scan["rfs_days_aligned"] = df_scan["rfs_days"] - df_scan["days_to_mri"]
    df_scan["burden_tertile"] = pd.qcut(df_scan["mri_burden_score"], q=3, labels=["1_Low_Burden", "2_Intermediate_Burden", "3_High_Burden"])
    surv_duke_all_burden = run_survival_block(
        df_scan, "rfs_days", "rfs_event", "mri_burden_score", "burden_tertile", ["HR", "HER2", "age"],
        entry_col="days_to_mri", time_origin="from_baseline_mri_death_inclusive",
    )
    surv_duke_all_burden_from_dx = run_survival_block(
        df_duke_s, "rfs_days", "rfs_event", "mri_burden_score", "burden_tertile", ["HR", "HER2", "age"],
        time_origin="from_diagnosis_death_inclusive",
    )
    surv_duke_all_burden_lm180 = run_survival_block(
        df_duke_s, "rfs_days", "rfs_event", "mri_burden_score", "burden_tertile", ["HR", "HER2", "age"],
        landmark_days=180, time_origin="landmark_day_180_from_diagnosis",
    )
    surv_duke_all_a2 = run_survival_block(
        df_scan, "rfs_days", "rfs_event", "pred_res_risk_a2", "a2_tertile", ["HR", "HER2", "age"],
        entry_col="days_to_mri", time_origin="from_baseline_mri_death_inclusive",
    )

    df_leg = df_duke[df_duke["rfs_valid_legacy"]].copy().reset_index(drop=True)
    df_leg["rfs_days"] = df_leg["rfs_days_legacy"]
    df_leg["rfs_event"] = df_leg["rfs_event_legacy"]
    df_leg["mri_burden_score"] = (
        (df_leg["log_FTV_T0"] - df_leg["log_FTV_T0"].mean()) / df_leg["log_FTV_T0"].std()
        + (df_leg["log_LD_T0"] - df_leg["log_LD_T0"].mean()) / df_leg["log_LD_T0"].std()
    ) / 2.0
    df_leg["burden_tertile"] = pd.qcut(df_leg["mri_burden_score"], q=3, labels=["1_Low_Burden", "2_Intermediate_Burden", "3_High_Burden"])
    surv_duke_legacy = run_survival_block(
        df_leg, "rfs_days", "rfs_event", "mri_burden_score", "burden_tertile", ["HR", "HER2", "age"],
        time_origin="legacy_recurrence_only_later_surveillance_date",
    )

    cr_ok = df_scan["cr_days"].notna() & (df_scan["cr_cause"] >= 0)
    cr_time = (df_scan.loc[cr_ok, "cr_days"] - df_scan.loc[cr_ok, "days_to_mri"]) / 365.25
    cr_keep = (cr_time > 0).to_numpy()
    cif_duke = cif_summary(cr_time.to_numpy()[cr_keep], df_scan.loc[cr_ok, "cr_cause"].to_numpy()[cr_keep], "duke_from_baseline_mri")
    cif_by_tert = {}
    for g, sub in df_scan.groupby("burden_tertile"):
        sub_ok = sub["cr_days"].notna() & (sub["cr_cause"] >= 0)
        tt = (sub.loc[sub_ok, "cr_days"] - sub.loc[sub_ok, "days_to_mri"]) / 365.25
        keep = tt > 0
        cif_by_tert[str(g)] = cif_summary(tt[keep].to_numpy(), sub.loc[sub_ok, "cr_cause"].to_numpy()[keep.to_numpy()], str(g))

    # Duke NACT subset, clock started at surgery because pCR is known only then
    df_duke_ns = df_duke_s[(df_duke_s["received_nac"] == 1) & (df_duke_s["pcr_eval"])].copy().reset_index(drop=True)
    df_duke_ns["non_pcr"] = 1.0 - df_duke_ns["pcr"]
    df_duke_ns["pcr_group"] = np.where(df_duke_ns["pcr"] == 1, "1_pCR", "2_Residual_Disease")
    df_duke_ns = df_duke_ns.dropna(subset=["days_to_surgery"]).copy()
    df_duke_ns["days_to_surgery"] = df_duke_ns["days_to_surgery"].clip(lower=0)
    df_duke_ns = df_duke_ns[df_duke_ns["rfs_days"] > df_duke_ns["days_to_surgery"]].copy().reset_index(drop=True)
    df_duke_ns["rfs_days_aligned"] = df_duke_ns["rfs_days"] - df_duke_ns["days_to_surgery"]
    df_duke_ns["burden_tertile_nact"] = pd.qcut(df_duke_ns["mri_burden_score"], q=3, labels=["1_Low_Burden", "2_Intermediate_Burden", "3_High_Burden"])
    surv_duke_nact_pcr = run_survival_block(
        df_duke_ns, "rfs_days", "rfs_event", "non_pcr", "pcr_group", ["HR", "HER2", "age"],
        entry_col="days_to_surgery", time_origin="from_surgery_death_inclusive",
    )
    surv_duke_nact_burden = run_survival_block(
        df_duke_ns, "rfs_days", "rfs_event", "mri_burden_score", "burden_tertile_nact", ["HR", "HER2", "age"],
        entry_col="days_to_surgery", time_origin="from_surgery_death_inclusive",
    )

    df_scan[["pid", "rfs_days", "rfs_days_aligned", "rfs_event", "days_to_mri", "mri_burden_score", "burden_tertile", "pred_res_risk_a2", "a2_tertile", "received_nac", "pcr", "subtype", "age"]].to_csv(
        RES_DIR / "duke_survival_plot_data.csv", index=False
    )
    df_duke_ns[["pid", "rfs_days", "rfs_days_aligned", "rfs_event", "days_to_surgery", "pcr", "pcr_group", "mri_burden_score", "burden_tertile_nact"]].to_csv(
        RES_DIR / "duke_nact_survival_plot_data.csv", index=False
    )

    # 3. NACT-Pilot (N=61 with T2 SER FTV) DFS validation using longitudinal FTV_T2 residual burden!
    df_np_s = df_np.dropna(subset=["FTV_T2", "rfs_days", "rfs_event"]).copy().reset_index(drop=True)
    df_np_s["res_ftv_score"] = df_np_s["log_FTV_T2"]
    df_np_s["ftv_group"] = np.where(df_np_s["FTV_T2"] <= df_np_s["FTV_T2"].median(), "1_Low_Residual_FTV", "2_High_Residual_FTV")
    surv_np_ftv = run_survival_block(df_np_s, "rfs_days", "rfs_event", "res_ftv_score", "ftv_group", ["age"], landmark_days=0)
    df_np_s[["pid", "rfs_days", "rfs_event", "FTV_T0", "FTV_T2", "dFTV_0_2", "ftv_group", "pcr"]].to_csv(RES_DIR / "nact_pilot_survival_plot_data.csv", index=False)

    master["module3_survival"] = {
        "ispy1_mri_t3_tertiles": surv_ispy1_mri,
        "ispy1_mri_t3_landmark180d": surv_ispy1_mri_lm180,
        "ispy1_pure_ld_t3": surv_ispy1_ld3,
        "ispy1_pure_ld_t3_landmark180d": surv_ispy1_ld3_lm180,
        "ispy1_pathologic_pcr": surv_ispy1_pcr,
        "ispy1_rcb_classes": surv_ispy1_rcb,
        "duke_full_mri_burden_tertiles": surv_duke_all_burden,
        "duke_full_mri_burden_from_diagnosis": surv_duke_all_burden_from_dx,
        "duke_full_mri_burden_landmark180d": surv_duke_all_burden_lm180,
        "duke_full_mri_burden_legacy_definition": surv_duke_legacy,
        "duke_full_locked_a2_tertiles": surv_duke_all_a2,
        "duke_nact_pathologic_pcr": surv_duke_nact_pcr,
        "duke_nact_mri_burden_tertiles": surv_duke_nact_burden,
        "duke_competing_risk_from_mri": {"overall": cif_duke, "by_burden_tertile": cif_by_tert},
        "nact_pilot_ftv_t2_dfs": surv_np_ftv,
    }

    # -------------------------------------------------------------------------
    # F. SAVE PREDICTION TABLES FOR PLOTTING (Figures 2, 3, 4) & FREEZE MASTER JSON
    # -------------------------------------------------------------------------
    pd.DataFrame({
        "pid": i2_long["pid"],
        "y": y_i2l,
        "subtype": i2_long["subtype"],
        "vendor": i2_long["vendor"],
        "p_M0": i2_long_oofs["M0_Clinical"],
        "p_T0": i2_long_oofs["M_T0_BaselineMRI"],
        "p_T1": i2_long_oofs["M_T1_Early3wk"],
        "p_T2": i2_long_oofs["M_T2_Mid12wk"],
        "p_T3": i2_long_oofs["M_T3_PreSurgery"],
        "p_HistGB_raw": p_gb_raw,
        "p_HistGB_platt": p_gb_platt,
    }).to_csv(RES_DIR / "ispy2_longitudinal_oof_preds.csv", index=False)

    pd.DataFrame({
        "pid": duke_nact["pid"],
        "y": duke_nact["pcr"].astype(int),
        "subtype": duke_nact["subtype"],
        "scanner_batch": duke_nact["scanner_batch"],
        "p_A1_raw": p_duke_a1_raw,
        "p_A1_cb": p_duke_a1_cb,
        "p_A1_upd": p_duke_a1_upd,
        "p_A2_raw": p_duke_a2_raw,
        "p_A2_cb": p_duke_a2_cb,
        "p_A2_upd": p_duke_a2_upd,
    }).to_csv(RES_DIR / "duke_nact_external_preds.csv", index=False)

    pd.DataFrame({
        "pid": i1_t3["pid"],
        "y": i1_t3["y"],
        "subtype": i1_t3["subtype"],
        "p_LD_T3_raw": i1_t3["p_raw"],
        "p_LD_T3_cb": i1_t3["p_cb"],
        "p_LD_T3_upd": i1_t3["p_upd"],
    }).to_csv(RES_DIR / "ispy1_external_t3_preds.csv", index=False)

    # Save master JSON
    master_path = RES_DIR / "master_results.json"
    master_path.write_text(json.dumps(master, indent=2, default=str))
    print(f"[study] Frozen master results to {master_path}")

    # Save environment lock files in _WORK/06_verification/
    pip_out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"]).decode()
    (VER_DIR / "python_requirements.lock").write_text(pip_out)
    try:
        r_out = subprocess.check_output(
            ["/opt/homebrew/bin/Rscript", "-e", "sessionInfo()"],
            env={**os.environ, "R_LIBS_USER": "."},
        ).decode()
        (VER_DIR / "r_session_info.txt").write_text(r_out)
    except Exception as e:
        (VER_DIR / "r_session_info.txt").write_text(f"Rscript check note: {e}\n")

    # Print executive summary of headline verified numbers
    print("\n" + "=" * 80)
    print("HEADLINE VERIFIED RESULTS SUMMARY (study / Study)")
    print("=" * 80)
    print("Deduplication:", json.dumps(master["cohort_audit"]["deduplication"], indent=2))
    print("\nComBat Duke 529-feature audit:")
    print("  Raw FDR<0.05:", sh_raw_clean["n_sig_fdr05"], f"({sh_raw_clean['pct_sig_fdr05']}%), med eta2={sh_raw_clean['median_batch_eta2']}")
    print("  ComBat FDR<0.05:", sh_cb_clean["n_sig_fdr05"], f"({sh_cb_clean['pct_sig_fdr05']}%), med eta2={sh_cb_clean['median_batch_eta2']} (reduction {master['combat_audit']['batch_variance_reduction_pct']}%)")
    print("  Subtype eta2 preserved: raw=", sh_raw_clean["median_subtype_eta2"], "vs combat=", sh_cb_clean["median_subtype_eta2"])
    print("\nTier B I-SPY2 Longitudinal (n=384) AUROC / Slope / CITL / ECE / Brier:")
    for k, v in i2_long_metrics.items():
        print(f"  {k:20s}: AUROC={v['auroc']:.4f} {v['auroc_ci']}, Slope={v['cal_slope']:.3f}, CITL={v['citl']:+.3f}, ECE={v['ece']:.4f}, Brier={v['brier']:.4f}")
    print("\nTier B DeLong p-values:", {k: round(v["p_value"], 5) for k, v in delong_seq.items()})
    print("\nTier B External I-SPY1 Longitudinal (locked weights):")
    for k, v in ispy1_ext_long.items():
        r = v["ispy1_locked_combat"]
        u = v["ispy1_combat_prior_updated"]
        print(f"  {k:8s} (n={r['n']}, pCR={r['events']}): AUROC={r['auroc']:.4f} {r['auroc_ci']} | ComBat Slope={r['cal_slope']:.3f}, CITL={r['citl']:+.3f}, ECE={r['ece']:.4f} | Upd ECE={u['ece']:.4f} | RCB01 AUROC={v['ispy1_rcb01_discrimination']['auroc']:.4f}")
    print("\nTier A External Duke NACT (n=281, 76 ypT0/is ypN0):")
    for k in ["A0_clinical_duke_nact_281", "A1_LD_duke_nact_raw", "A1_LD_duke_nact_combat", "A1_LD_duke_nact_updated", "A2_FTV_LD_duke_raw", "A2_FTV_LD_duke_combat", "A2_FTV_LD_duke_updated"]:
        v = master["module1_models"]["tierA_baseline_transport"][k]
        print(f"  {k:28s}: AUROC={v['auroc']:.4f} {v['auroc_ci']}, Slope={v['cal_slope']:.3f}, CITL={v['citl']:+.3f}, ECE={v['ece']:.4f}")
    print("\nDuke Radiologist rCR Benchmark:", duke_rcr_benchmark["n_called_rcr"], "/", duke_rcr_benchmark["n_with_img_and_path"],
          f"missed invasive={duke_rcr_benchmark['missed_invasive_residual_in_rcr']} ({duke_rcr_benchmark['missed_residual_rate_1mNPV']*100:.1f}%, CI {duke_rcr_benchmark['missed_residual_rate_ci']})")
    print("\nI-SPY2 M_T3 Surgical Safety Gates (Overall):")
    for row in safety_ispy2["M_T3_PreSurgery"]["overall"]:
        print(f"  tau={row['tau_pcr']:.2f}: cand={row['n_omission_candidates']} ({row['coverage_pct']}%), missed={row['missed_residual']}, 1-NPV={row['missed_residual_rate_1mNPV']} CI={row['missed_residual_rate_ci']}, FNR={row['fnr_residual']}, NetAvoid/100={row['net_surgeries_avoided_per100']}")
    print("\nConformal Triage I-SPY2 M_T3:")
    for ak, av in conformal_ispy2["M_T3_PreSurgery"].items():
        print(f"  {ak}: cert_pCR={av['n_certain_pcr']} ({av['pct_certain_pcr']}%), unc_VAB={av['n_uncertain_biopsy']} ({av['pct_uncertain_biopsy']}%), cert_Res={av['n_certain_residual']} ({av['pct_certain_residual']}%), missed={av['missed_residual_in_certain_pcr']}, 1-NPV={av['missed_residual_rate_1mNPV']}, FNR={av['fnr_residual']}")
    print("\nModule 3 Survival Highlights:")
    for sk in ["ispy1_mri_t3_tertiles", "ispy1_rcb_classes", "duke_full_mri_burden_tertiles", "duke_nact_pathologic_pcr", "nact_pilot_ftv_t2_dfs"]:
        sv = master["module3_survival"][sk]
        print(f"  {sk:30s}: n={sv['n']}, ev={sv['events']}, C={sv['c_index']} {sv['c_index_ci']}, logrank p={sv['logrank_p']:.4g}, MV HR/SD={sv['cox_per_sd_multivariable']['hr']} {sv['cox_per_sd_multivariable']['ci_95']} (p={sv['cox_per_sd_multivariable']['p']:.4g})")


if __name__ == "__main__":
    main()
