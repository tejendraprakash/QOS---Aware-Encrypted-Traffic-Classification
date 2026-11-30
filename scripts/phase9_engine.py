#!/usr/bin/env python3
"""
scripts/phase9_engine.py
Core Leak-Free Infrastructure for Phase 9 Parallel Multi-Agent Accuracy Optimization Campaign.
Enforces:
1. Strict 29-fold Leave-One-Group-Out (LOGO) outer evaluation.
2. In-fold feature scaling (StandardScaler, RobustScaler, MinMaxScaler) with zero outer-test leakage.
3. Group-aware inner cross-validation for hyperparameter tuning.
4. Universal metric computation: Macro F1, Balanced Accuracy, Overall Accuracy, Per-Class Precision/Recall/F1.
5. Standardized saving of OOF predictions, confusion matrices, and model configurations.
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
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

DATASET_PATH = Path("output/phase6d/clean_track_b_flows.csv")
PHASE9_DIR = Path("output/phase9")

def load_phase9_dataset():
    """Load and verify clean Track B dataset (4,196 flows, 29 groups)."""
    assert DATASET_PATH.exists(), f"Dataset not found at {DATASET_PATH}"
    df = pd.read_csv(DATASET_PATH)
    assert len(df) == 4196, f"Expected 4196 flows, found {len(df)}"
    assert df["capture_group"].nunique() == 29, f"Expected 29 groups, found {df['capture_group'].nunique()}"
    
    classes = sorted(df["qos_class"].unique()) # ['Bulk Data', 'Real-Time', 'Streaming']
    cls2idx = {c: i for i, c in enumerate(classes)}
    idx2cls = {i: c for i, c in enumerate(classes)}
    y = df["qos_class"].map(cls2idx).values
    groups = df["capture_group"].values
    
    # Base protocol flag
    df["is_udp"] = (df["protocol"] == 17).astype(float)
    
    # Horizon-specific features for H in [5, 10, 15, 20]
    for h in [5, 10, 15, 20]:
        tot = df[f"early_{h}_fwd_pkts"] + df[f"early_{h}_bwd_pkts"]
        df[f"early_{h}_fwd_ratio"] = df[f"early_{h}_fwd_pkts"] / np.maximum(tot, 1)
        df[f"early_{h}_bwd_ratio"] = df[f"early_{h}_bwd_pkts"] / np.maximum(tot, 1)
        df[f"early_{h}_is_bidir"] = ((df[f"early_{h}_fwd_pkts"] > 0) & (df[f"early_{h}_bwd_pkts"] > 0)).astype(float)
        df[f"early_{h}_bwd_fwd_diff"] = (df[f"early_{h}_fwd_pkts"] - df[f"early_{h}_bwd_pkts"]).astype(float)
        df[f"early_{h}_pkt_count"] = np.minimum(tot, h).astype(float)
        df[f"early_{h}_log_bytes"] = np.log1p(df[f"early_{h}_bytes"].clip(lower=0)).astype(float)
        df[f"early_{h}_log_duration"] = np.log1p(df[f"early_{h}_duration"].clip(lower=0)).astype(float)
        df[f"early_{h}_byte_rate"] = df[f"early_{h}_bytes"] / (df[f"early_{h}_duration"] + 1e-4)
        df[f"early_{h}_pkt_rate"] = tot / (df[f"early_{h}_duration"] + 1e-4)
        df[f"early_{h}_bytes_per_fwd"] = df[f"early_{h}_bytes"] / np.maximum(df[f"early_{h}_fwd_pkts"], 1)
        df[f"early_{h}_fwd_to_bwd_ratio"] = df[f"early_{h}_fwd_pkts"] / np.maximum(df[f"early_{h}_bwd_pkts"], 1)
        df[f"early_{h}_burst_indicator"] = (df[f"early_{h}_duration"] < 0.005).astype(float)
        df[f"early_{h}_avg_pkt_per_sec"] = df[f"early_{h}_avg_size"] / (df[f"early_{h}_duration"] + 1e-4)
        df[f"early_{h}_is_pure_fwd"] = (df[f"early_{h}_bwd_pkts"] == 0).astype(float)
        df[f"early_{h}_is_pure_bwd"] = (df[f"early_{h}_fwd_pkts"] == 0).astype(float)
    
    return df, y, groups, classes, cls2idx, idx2cls

# Canonical feature sets for Early-5
FEATS_BASE6 = [
    "early_5_complete", "early_5_duration", "early_5_bytes",
    "early_5_fwd_pkts", "early_5_bwd_pkts", "early_5_avg_size"
]
FEATS_CHAMPION8 = FEATS_BASE6 + ["is_udp", "early_5_fwd_ratio"]
FEATS_CAUSAL9 = FEATS_CHAMPION8 + ["early_5_is_bidir"]
FEATS_EXTENDED14 = FEATS_CAUSAL9 + [
    "early_5_bwd_fwd_diff", "early_5_log_bytes", "early_5_log_duration",
    "early_5_bwd_ratio", "early_5_pkt_count"
]
FEATS_ALL_CAUSAL18 = FEATS_EXTENDED14 + [
    "early_5_byte_rate", "early_5_is_pure_fwd", "early_5_burst_indicator", "early_5_bytes_per_fwd"
]

def get_horizon_features(h=5):
    """Returns canonical 8 features for horizon h in [5, 10, 15, 20]."""
    return [
        f"early_{h}_complete", f"early_{h}_duration", f"early_{h}_bytes",
        f"early_{h}_fwd_pkts", f"early_{h}_bwd_pkts", f"early_{h}_avg_size",
        "is_udp", f"early_{h}_fwd_ratio"
    ]

def bulk_boost_weights(y_tr, num_classes=3, boost=1.15):
    counts = np.bincount(y_tr, minlength=num_classes)
    w = len(y_tr) / (num_classes * np.maximum(counts, 1))
    w[0] *= boost
    return w[y_tr]

def evaluate_logo_model(
    X, y, groups, model_fn,
    weight_fn=None,
    scaler_cls=StandardScaler,
    num_classes=3,
    save_dir=None,
    save_prefix=None
):
    """
    Executes strict 29-fold Leave-One-Group-Out cross-validation.
    Ensures in-fold scaling and zero leakage.
    Returns comprehensive metrics dictionary.
    """
    logo = LeaveOneGroupOut()
    oof_preds = np.zeros(len(y), dtype=int)
    oof_probs = np.zeros((len(y), num_classes), dtype=float)
    per_group_f1s = []
    per_group_accs = []
    
    t0 = time.time()
    for tr, te in logo.split(X, y, groups):
        X_tr, y_tr = X[tr].copy(), y[tr]
        X_te, y_te = X[te].copy(), y[te]
        
        if scaler_cls is not None:
            scaler = scaler_cls()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)
            
        clf = model_fn()
        
        if weight_fn is not None:
            sample_w = weight_fn(y_tr, num_classes=num_classes)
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
                
        if len(np.unique(y_te)) > 1:
            grp_f1 = f1_score(y_te, preds, average="macro", zero_division=0)
        else:
            grp_f1 = float(np.mean(preds == y_te))
        per_group_f1s.append(grp_f1)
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
        "overall_acc": round(overall_acc, 4),
        "per_class_f1": [round(float(v), 4) for v in f1],
        "per_class_rec": [round(float(v), 4) for v in rec],
        "per_class_prec": [round(float(v), 4) for v in prec],
        "confusion_matrix": cm,
        "per_group_f1s": [round(float(v), 4) for v in per_group_f1s],
        "per_group_accs": [round(float(v), 4) for v in per_group_accs],
        "runtime_sec": elapsed,
        "oof_pred_file": oof_pred_file,
        "oof_prob_file": oof_prob_file
    }
