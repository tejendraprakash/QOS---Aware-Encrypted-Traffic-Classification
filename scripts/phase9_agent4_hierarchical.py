#!/usr/bin/env python3
"""
scripts/phase9_agent4_hierarchical.py
PHASE 9 - AGENT 4: HIERARCHICAL CLASSIFICATION
Explores:
Architecture A: Stage 1 = Bulk Data vs Non-Bulk; Stage 2 = Real-Time vs Streaming
Architecture B: Stage 1 = Real-Time vs Non-RT; Stage 2 = Streaming vs Bulk Data
Architecture C: Stage 1 = Streaming vs Non-Streaming; Stage 2 = Real-Time vs Bulk
Strict 29-fold LOGO cross-validation with zero stage leakage.
Saves artifacts to output/phase9/agent4_hierarchical/.
"""

import sys
sys.path.append('scripts')
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
from phase9_engine import (
    load_phase9_dataset,
    FEATS_CHAMPION8,
    FEATS_CAUSAL9,
    PHASE9_DIR
)

OUT_DIR = PHASE9_DIR / "agent4_hierarchical"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def evaluate_hierarchy(X, y, groups, arch_name, arch_slug, stage1_target, stage2_pair, c_val=50.0, feat_desc="Champion 8"):
    """
    Evaluates a 2-stage hierarchical classifier under 29-fold LOGO.
    Classes: 0 = Bulk Data, 1 = Real-Time, 2 = Streaming
    stage1_target: class index separated in stage 1 (e.g. 0 for Bulk)
    stage2_pair: tuple of remaining 2 class indices (e.g. (1, 2) for RT vs Streaming)
    """
    logo = LeaveOneGroupOut()
    oof_preds = np.zeros(len(y), dtype=int)
    t0 = time.time()
    
    for tr, te in logo.split(X, y, groups):
        X_tr, y_tr = X[tr].copy(), y[tr]
        X_te, y_te = X[te].copy(), y[te]
        
        # In-fold scaling
        scaler1 = StandardScaler()
        X_tr_sc = scaler1.fit_transform(X_tr)
        X_te_sc = scaler1.transform(X_te)
        
        # Stage 1: Target vs Non-Target
        y_tr_s1 = (y_tr == stage1_target).astype(int)
        clf_s1 = SVC(C=c_val, kernel="rbf", gamma="scale", class_weight="balanced", max_iter=3000, random_state=42)
        clf_s1.fit(X_tr_sc, y_tr_s1)
        pred_s1 = clf_s1.predict(X_te_sc)
        
        # Stage 2: Train only on remaining pair in training fold
        mask_s2_tr = (y_tr == stage2_pair[0]) | (y_tr == stage2_pair[1])
        X_tr_s2 = X_tr[mask_s2_tr]
        y_tr_s2 = y_tr[mask_s2_tr]
        
        scaler2 = StandardScaler()
        X_tr_s2_sc = scaler2.fit_transform(X_tr_s2)
        X_te_s2_sc = scaler2.transform(X_te)
        
        clf_s2 = SVC(C=c_val, kernel="rbf", gamma="scale", class_weight="balanced", max_iter=3000, random_state=42)
        clf_s2.fit(X_tr_s2_sc, y_tr_s2)
        pred_s2 = clf_s2.predict(X_te_s2_sc)
        
        # Combine hierarchical predictions
        fold_final = np.where(pred_s1 == 1, stage1_target, pred_s2)
        oof_preds[te] = fold_final
        
    elapsed = round(time.time() - t0, 2)
    macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    bal_acc = float(balanced_accuracy_score(y, oof_preds))
    overall_acc = float(accuracy_score(y, oof_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(y, oof_preds, average=None, zero_division=0)
    cm = confusion_matrix(y, oof_preds, normalize="true").tolist()
    
    # Save OOF prediction array
    pred_filename = f"oof_pred_{arch_slug}.npy"
    np.save(OUT_DIR / pred_filename, oof_preds)
    
    return {
        "name": arch_name,
        "family": "Hierarchical",
        "arch_slug": arch_slug,
        "stage1_isolated": stage1_target,
        "stage2_classes": list(stage2_pair),
        "C": c_val,
        "features": feat_desc,
        "macro_f1": round(macro_f1, 4),
        "balanced_acc": round(bal_acc, 4),
        "overall_acc": round(overall_acc, 4),
        "per_class_f1": [round(float(v), 4) for v in f1],
        "per_class_rec": [round(float(v), 4) for v in rec],
        "per_class_prec": [round(float(v), 4) for v in prec],
        "confusion_matrix": cm,
        "oof_pred_file": pred_filename,
        "runtime_sec": elapsed
    }

def main():
    print("=" * 70)
    print("PHASE 9 - AGENT 4: HIERARCHICAL CLASSIFICATION BENCHMARK")
    print("=" * 70)
    
    df, y, groups, classes, cls2idx, idx2cls = load_phase9_dataset()
    X8 = df[FEATS_CHAMPION8].values.astype(float)
    X9 = df[FEATS_CAUSAL9].values.astype(float)
    
    # Core architectures + hyperparameter / feature variations
    hierarchies = [
        # Primary Architectures (Champion 8, C=50)
        ("Architecture A: Stage 1 (Bulk vs Non-Bulk) -> Stage 2 (RT vs Streaming)", "hierarchical_arch_a", 0, (1, 2), 50.0, X8, "Champion 8"),
        ("Architecture B: Stage 1 (Real-Time vs Non-RT) -> Stage 2 (Streaming vs Bulk)", "hierarchical_arch_b", 1, (0, 2), 50.0, X8, "Champion 8"),
        ("Architecture C: Stage 1 (Streaming vs Non-Streaming) -> Stage 2 (Real-Time vs Bulk)", "hierarchical_arch_c", 2, (0, 1), 50.0, X8, "Champion 8"),
        
        # Architecture A Variations
        ("Architecture A (C=20, Champion 8)", "hierarchical_arch_a_c20", 0, (1, 2), 20.0, X8, "Champion 8"),
        ("Architecture A (C=100, Champion 8)", "hierarchical_arch_a_c100", 0, (1, 2), 100.0, X8, "Champion 8"),
        ("Architecture A (C=50, Causal 9)", "hierarchical_arch_a_causal9", 0, (1, 2), 50.0, X9, "Causal 9"),
        
        # Architecture B & C with Causal 9
        ("Architecture B (C=50, Causal 9)", "hierarchical_arch_b_causal9", 1, (0, 2), 50.0, X9, "Causal 9"),
        ("Architecture C (C=50, Causal 9)", "hierarchical_arch_c_causal9", 2, (0, 1), 50.0, X9, "Causal 9"),
    ]
    
    results = []
    for name, slug, s1_target, s2_pair, c_val, X_mat, feat_desc in hierarchies:
        print(f"Evaluating {name}...")
        res = evaluate_hierarchy(X_mat, y, groups, name, slug, s1_target, s2_pair, c_val=c_val, feat_desc=feat_desc)
        results.append(res)
        print(f"  -> Macro F1: {res['macro_f1']:.4f} | Bal Acc: {res['balanced_acc']:.4f} | Acc: {res['overall_acc']:.4f} | Time: {res['runtime_sec']}s")

    df_res = pd.DataFrame([{
        "Architecture": r["name"],
        "Features": r["features"],
        "C": r["C"],
        "Macro_F1": r["macro_f1"],
        "Balanced_Accuracy": r["balanced_acc"],
        "Accuracy": r["overall_acc"],
        "Bulk_Data_Recall": r["per_class_rec"][0],
        "Real_Time_Recall": r["per_class_rec"][1],
        "Streaming_Recall": r["per_class_rec"][2],
        "Runtime_Sec": r["runtime_sec"]
    } for r in results]).sort_values("Macro_F1", ascending=False)
    
    csv_path = OUT_DIR / "hierarchical_comparison.csv"
    df_res.to_csv(csv_path, index=False)
    
    json_path = OUT_DIR / "agent4_hierarchical_results.json"
    with open(json_path, "w") as fp:
        json.dump(results, fp, indent=2)
        
    print(f"\n[DONE] Agent 4 completed {len(results)} hierarchical experiments.")
    print(f"Saved results to: {csv_path} and {json_path}")

if __name__ == "__main__":
    main()
