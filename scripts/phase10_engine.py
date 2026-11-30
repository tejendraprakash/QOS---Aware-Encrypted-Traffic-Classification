#!/usr/bin/env python3
"""
scripts/phase10_engine.py
Core Leak-Free Infrastructure for Phase 10 70%+ Breakthrough Multi-Agent Campaign.
Enforces:
1. Strict 29-fold Leave-One-Group-Out (LOGO) cross-validation across all 4,196 flows.
2. In-fold feature scaling and representation transformation (zero test fold leakage).
3. Extraction of multi-horizon sequential features and inter-horizon burst deltas.
4. Adaptive confidence routing across packet horizons (H5 -> H10 -> H15/20).
5. Group-shift domain generalization sample weighting and loss functions.
6. Standardized metric reporting and prediction caching in output/phase10/.
"""

import sys
import os
os.environ['LOKY_MAX_CPU_COUNT'] = '4'
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer, PowerTransformer

DATASET_PATH = Path("output/phase6d/clean_track_b_flows.csv")
PHASE10_DIR = Path("output/phase10")

def load_phase10_dataset():
    """Load clean Track B dataset (4,196 flows, 29 groups) and extract all causal features."""
    assert DATASET_PATH.exists(), f"Dataset not found at {DATASET_PATH}"
    df = pd.read_csv(DATASET_PATH)
    assert len(df) == 4196, f"Expected 4196 flows, found {len(df)}"
    assert df["capture_group"].nunique() == 29, f"Expected 29 groups, found {df['capture_group'].nunique()}"
    
    classes = sorted(df["qos_class"].unique()) # ['Bulk Data', 'Real-Time', 'Streaming']
    cls2idx = {c: i for i, c in enumerate(classes)}
    idx2cls = {i: c for i, c in enumerate(classes)}
    y = df["qos_class"].map(cls2idx).values
    groups = df["capture_group"].values
    
    df["is_udp"] = (df["protocol"] == 17).astype(float)
    
    # 1. Horizon-specific features for H in [5, 10, 15, 20]
    for h in [5, 10, 15, 20]:
        tot = df[f"early_{h}_fwd_pkts"] + df[f"early_{h}_bwd_pkts"]
        df[f"early_{h}_fwd_ratio"] = df[f"early_{h}_fwd_pkts"] / np.maximum(tot, 1)
        df[f"early_{h}_bwd_ratio"] = df[f"early_{h}_bwd_pkts"] / np.maximum(tot, 1)
        df[f"early_{h}_is_bidir"] = ((df[f"early_{h}_fwd_pkts"] > 0) & (df[f"early_{h}_bwd_pkts"] > 0)).astype(float)
        df[f"early_{h}_bwd_fwd_diff"] = (df[f"early_{h}_fwd_pkts"] - df[f"early_{h}_bwd_pkts"]).astype(float)
        df[f"early_{h}_pkt_count"] = np.minimum(tot, h).astype(float)
        df[f"early_{h}_log_bytes"] = np.log1p(df[f"early_{h}_bytes"].clip(lower=0)).astype(float)
        df[f"early_{h}_log_duration"] = np.log1p(df[f"early_{h}_duration"].clip(lower=0) * 1000.0).astype(float)
        df[f"early_{h}_byte_rate"] = df[f"early_{h}_bytes"] / (df[f"early_{h}_duration"] + 1e-4)
        df[f"early_{h}_pkt_rate"] = tot / (df[f"early_{h}_duration"] + 1e-4)
        df[f"early_{h}_bytes_per_fwd"] = df[f"early_{h}_bytes"] / np.maximum(df[f"early_{h}_fwd_pkts"], 1)
        df[f"early_{h}_fwd_to_bwd_ratio"] = df[f"early_{h}_fwd_pkts"] / np.maximum(df[f"early_{h}_bwd_pkts"], 1)
        df[f"early_{h}_burst_indicator"] = (df[f"early_{h}_duration"] < 0.005).astype(float)
        df[f"early_{h}_avg_pkt_per_sec"] = df[f"early_{h}_avg_size"] / (df[f"early_{h}_duration"] + 1e-4)
        df[f"early_{h}_is_pure_fwd"] = (df[f"early_{h}_bwd_pkts"] == 0).astype(float)
        df[f"early_{h}_is_pure_bwd"] = (df[f"early_{h}_fwd_pkts"] == 0).astype(float)

    # 2. Inter-Horizon Burst Deltas (Temporal Sequence Dynamics)
    # Step 1: Packets 1-5 (Early-5)
    # Step 2: Packets 6-10 (Delta Early-10 - Early-5)
    # Step 3: Packets 11-15 (Delta Early-15 - Early-10)
    # Step 4: Packets 16-20 (Delta Early-20 - Early-15)
    pairs = [(5, 10), (10, 15), (15, 20)]
    for h_prev, h_curr in pairs:
        delta_bytes = np.maximum(df[f"early_{h_curr}_bytes"] - df[f"early_{h_prev}_bytes"], 0)
        delta_dur = np.maximum(df[f"early_{h_curr}_duration"] - df[f"early_{h_prev}_duration"], 0)
        delta_fwd = np.maximum(df[f"early_{h_curr}_fwd_pkts"] - df[f"early_{h_prev}_fwd_pkts"], 0)
        delta_bwd = np.maximum(df[f"early_{h_curr}_bwd_pkts"] - df[f"early_{h_prev}_bwd_pkts"], 0)
        delta_tot = delta_fwd + delta_bwd
        
        df[f"delta_{h_prev}_{h_curr}_bytes"] = delta_bytes
        df[f"delta_{h_prev}_{h_curr}_duration"] = delta_dur
        df[f"delta_{h_prev}_{h_curr}_avg_size"] = delta_bytes / np.maximum(delta_tot, 1)
        df[f"delta_{h_prev}_{h_curr}_byte_rate"] = delta_bytes / (delta_dur + 1e-4)
        df[f"delta_{h_prev}_{h_curr}_fwd_ratio"] = delta_fwd / np.maximum(delta_tot, 1)
        
        # Pacing acceleration: ratio of rate in current slice vs previous slice
        prev_rate = df[f"early_{h_prev}_byte_rate"]
        curr_slice_rate = df[f"delta_{h_prev}_{h_curr}_byte_rate"]
        df[f"accel_{h_prev}_{h_curr}_rate"] = (curr_slice_rate + 1.0) / (prev_rate + 1.0)
        
    return df, y, groups, classes, cls2idx, idx2cls

# Canonical Feature Sets
FEATS_EARLY5 = [
    "early_5_complete", "early_5_duration", "early_5_bytes",
    "early_5_fwd_pkts", "early_5_bwd_pkts", "early_5_avg_size",
    "is_udp", "early_5_fwd_ratio"
]

FEATS_EARLY10 = [
    "early_10_complete", "early_10_duration", "early_10_bytes",
    "early_10_fwd_pkts", "early_10_bwd_pkts", "early_10_avg_size",
    "is_udp", "early_10_fwd_ratio"
]

FEATS_EARLY10_ENHANCED = FEATS_EARLY10 + [
    "delta_5_10_bytes", "delta_5_10_duration", "delta_5_10_avg_size",
    "delta_5_10_byte_rate", "delta_5_10_fwd_ratio", "accel_5_10_rate"
]

FEATS_EARLY20_ENHANCED = [
    "early_20_complete", "early_20_duration", "early_20_bytes",
    "early_20_fwd_pkts", "early_20_bwd_pkts", "early_20_avg_size",
    "is_udp", "early_20_fwd_ratio",
    "delta_5_10_bytes", "delta_5_10_avg_size", "delta_5_10_byte_rate",
    "delta_10_15_bytes", "delta_10_15_avg_size", "delta_10_15_byte_rate",
    "delta_15_20_bytes", "delta_15_20_avg_size", "delta_15_20_byte_rate"
]

def bulk_boost_weights(y_tr, num_classes=3, boost=1.15):
    counts = np.bincount(y_tr, minlength=num_classes)
    w = len(y_tr) / (num_classes * np.maximum(counts, 1))
    w[0] *= boost
    return w[y_tr]

def group_balanced_weights(y_tr, groups_tr, num_classes=3, boost=1.15):
    """
    Computes sample weights balancing both capture-group size and class prevalence,
    mitigating domain shift from dominant capture groups.
    """
    # Count per group
    unique_groups, group_counts = np.unique(groups_tr, return_counts=True)
    grp2cnt = dict(zip(unique_groups, group_counts))
    # Count per class
    cls_counts = np.bincount(y_tr, minlength=num_classes)
    
    weights = np.zeros(len(y_tr), dtype=float)
    for i in range(len(y_tr)):
        grp = groups_tr[i]
        c = y_tr[i]
        # Inversely proportional to group size and class size
        w = 1.0 / (np.sqrt(grp2cnt[grp]) * cls_counts[c])
        if c == 0:
            w *= boost
        weights[i] = w
    # Normalize to mean = 1.0
    return weights / np.mean(weights)

def evaluate_logo_model(
    X, y, groups, model_fn,
    weight_fn=None,
    scaler_cls=StandardScaler,
    num_classes=3,
    save_dir=None,
    save_prefix=None
):
    """Strict 29-Fold Leave-One-Group-Out Cross-Validation."""
    logo = LeaveOneGroupOut()
    oof_preds = np.zeros(len(y), dtype=int)
    oof_probs = np.zeros((len(y), num_classes), dtype=float)
    per_group_accs = []
    
    t0 = time.time()
    for tr, te in logo.split(X, y, groups):
        X_tr, y_tr, grp_tr = X[tr].copy(), y[tr], groups[tr]
        X_te, y_te = X[te].copy(), y[te]
        
        if scaler_cls is not None:
            scaler = scaler_cls()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)
            
        clf = model_fn()
        
        if weight_fn is not None:
            try:
                sample_w = weight_fn(y_tr, grp_tr)
            except TypeError:
                sample_w = weight_fn(y_tr)
            clf.fit(X_tr, y_tr, sample_weight=sample_w)
        else:
            clf.fit(X_tr, y_tr)
            
        preds = np.asarray(clf.predict(X_te)).ravel()
        oof_preds[te] = preds
        
        if hasattr(clf, "predict_proba"):
            try:
                probs = clf.predict_proba(X_te)
                if probs.shape[1] == num_classes:
                    oof_probs[te] = probs
            except Exception:
                pass
        elif hasattr(clf, "decision_function"):
            try:
                dec = clf.decision_function(X_te)
                exp_d = np.exp(dec - np.max(dec, axis=1, keepdims=True))
                oof_probs[te] = exp_d / np.sum(exp_d, axis=1, keepdims=True)
            except Exception:
                pass
                
        per_group_accs.append(float(np.mean(preds == y_te)))
        
    elapsed = round(time.time() - t0, 2)
    
    macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    bal_acc = float(balanced_accuracy_score(y, oof_preds))
    overall_acc = float(accuracy_score(y, oof_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(y, oof_preds, average=None, zero_division=0)
    cm = confusion_matrix(y, oof_preds, normalize="true").tolist()
    
    oof_pred_file = ""
    oof_prob_file = ""
    if save_dir and save_prefix:
        pred_path = Path(save_dir) / f"oof_pred_{save_prefix}.npy"
        prob_path = Path(save_dir) / f"oof_prob_{save_prefix}.npy"
        np.save(pred_path, oof_preds)
        np.save(prob_path, oof_probs)
        oof_pred_file = str(pred_path.name)
        oof_prob_file = str(prob_path.name)
        
    return {
        "macro_f1": round(macro_f1, 4),
        "balanced_acc": round(bal_acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "overall_acc": round(overall_acc, 4),
        "accuracy": round(overall_acc, 4),
        "per_class_f1": [round(float(v), 4) for v in f1],
        "per_class_rec": [round(float(v), 4) for v in rec],
        "per_class_prec": [round(float(v), 4) for v in prec],
        "confusion_matrix": cm,
        "per_group_accs": [round(float(v), 4) for v in per_group_accs],
        "runtime_sec": elapsed,
        "elapsed_s": elapsed,
        "oof_pred_file": oof_pred_file,
        "oof_prob_file": oof_prob_file,
        "oof_preds": oof_preds,
        "oof_probs": oof_probs
    }
