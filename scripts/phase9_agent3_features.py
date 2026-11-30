#!/usr/bin/env python3
"""
scripts/phase9_agent3_features.py
PHASE 9 - AGENT 3: FEATURE ENGINEERING AND SELECTION
Audits first-five-packet statistics, directional ratios, timing, and feature interactions.
Evaluates Base 6, Champion 8, Causal 9, Extended 14, and All Causal 18.
Saves artifacts to output/phase9/agent3_features/.
"""

import sys
sys.path.append('scripts')
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from phase9_engine import (
    load_phase9_dataset,
    evaluate_logo_model,
    bulk_boost_weights,
    FEATS_BASE6,
    FEATS_CHAMPION8,
    FEATS_CAUSAL9,
    FEATS_EXTENDED14,
    FEATS_ALL_CAUSAL18,
    PHASE9_DIR
)

OUT_DIR = PHASE9_DIR / "agent3_features"

def main():
    print("=" * 70)
    print("PHASE 9 - AGENT 3: FEATURE ENGINEERING & ABLATION")
    print("=" * 70)
    
    df, y, groups, classes, cls2idx, idx2cls = load_phase9_dataset()
    
    # 1. Feature Importance Rankings on ALL 18 Causal Features
    X18 = df[FEATS_ALL_CAUSAL18].values.astype(float)
    scaler = StandardScaler()
    X18_sc = scaler.fit_transform(X18)
    
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")
    rf.fit(X18_sc, y)
    gini_imp = rf.feature_importances_
    mi_scores = mutual_info_classif(X18_sc, y, random_state=42)
    
    df_fi = pd.DataFrame({
        "Feature": FEATS_ALL_CAUSAL18,
        "RF_Gini_Importance": np.round(gini_imp, 4),
        "Mutual_Information": np.round(mi_scores, 4)
    }).sort_values("RF_Gini_Importance", ascending=False)
    
    fi_csv = OUT_DIR / "feature_importance.csv"
    df_fi.to_csv(fi_csv, index=False)
    print("Feature Importance Rankings:")
    print(df_fi.to_string(index=False))
    
    # 2. Comprehensive Ablation across Feature Sets on RBF SVM (C=50.0)
    feature_sets = [
        ("Set A: Base 6 Features", FEATS_BASE6),
        ("Set B: Champion 8 Features", FEATS_CHAMPION8),
        ("Set C: Causal 9 (+is_bidir)", FEATS_CAUSAL9),
        ("Set D: Extended 14 Features", FEATS_EXTENDED14),
        ("Set E: All Causal 18 Features", FEATS_ALL_CAUSAL18),
    ]
    
    results = []
    ablation_rows = []
    
    for f_name, f_list in feature_sets:
        X_sub = df[f_list].values.astype(float)
        
        # Test on RBF SVM (C=50.0, balanced)
        svm_name = f"RBF SVM (C=50) on {f_name}"
        print(f"\nEvaluating {svm_name} ({len(f_list)} feats)...")
        res_svm = evaluate_logo_model(
            X_sub, y, groups,
            model_fn=lambda: SVC(C=50.0, kernel="rbf", gamma="scale", class_weight="balanced", max_iter=4000, random_state=42),
            scaler_cls=StandardScaler,
            save_dir=OUT_DIR,
            save_prefix=f"svm_{f_name[:5].replace(' ', '_').lower()}"
        )
        res_svm.update({
            "name": svm_name,
            "family": "SVM Feature Ablation",
            "feature_set": f_name,
            "feature_count": len(f_list)
        })
        results.append(res_svm)
        print(f"  -> Macro F1: {res_svm['macro_f1']:.4f} | Bal Acc: {res_svm['balanced_acc']:.4f} | Acc: {res_svm['overall_acc']:.4f}")
        
        # Test on LightGBM Tuned (Bulk 1.15x)
        lgb_name = f"LightGBM on {f_name}"
        print(f"Evaluating {lgb_name} ({len(f_list)} feats)...")
        res_lgb = evaluate_logo_model(
            X_sub, y, groups,
            model_fn=lambda: XGBClassifier(max_depth=5, learning_rate=0.08, n_estimators=100, min_child_weight=2, reg_alpha=0.1, reg_lambda=1.5, random_state=42, n_jobs=2, eval_metric="mlogloss"),
            weight_fn=lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15),
            scaler_cls=None,
            save_dir=OUT_DIR,
            save_prefix=f"xgb_{f_name[:5].replace(' ', '_').lower()}"
        )
        res_lgb.update({
            "name": lgb_name,
            "family": "XGBoost Feature Ablation",
            "feature_set": f_name,
            "feature_count": len(f_list)
        })
        results.append(res_lgb)
        print(f"  -> Macro F1: {res_lgb['macro_f1']:.4f} | Bal Acc: {res_lgb['balanced_acc']:.4f} | Acc: {res_lgb['overall_acc']:.4f}")
        
        ablation_rows.append({
            "Feature_Set": f_name,
            "Feature_Count": len(f_list),
            "SVM_Macro_F1": res_svm["macro_f1"],
            "SVM_Bal_Acc": res_svm["balanced_acc"],
            "SVM_Overall_Acc": res_svm["overall_acc"],
            "XGB_Macro_F1": res_lgb["macro_f1"],
            "XGB_Bal_Acc": res_lgb["balanced_acc"],
            "XGB_Overall_Acc": res_lgb["overall_acc"],
        })
        
    df_ab = pd.DataFrame(ablation_rows)
    ab_csv = OUT_DIR / "feature_ablation_results.csv"
    df_ab.to_csv(ab_csv, index=False)
    
    json_path = OUT_DIR / "agent3_feature_results.json"
    with open(json_path, "w") as fp:
        json.dump(results, fp, indent=2)
        
    print(f"\n[DONE] Agent 3 completed {len(results)} ablation experiments.")
    print(f"Saved results to: {ab_csv} and {json_path}")

if __name__ == "__main__":
    main()
