#!/usr/bin/env python3
"""
scripts/phase9_agent1_svm.py
PHASE 9 - AGENT 1: ADVANCED SVM OPTIMIZATION
Explores C in [10, 20, 50, 75, 100, 150, 200], gamma in ['scale', 'auto', 0.1, 0.2, 0.5],
kernels (RBF, LinearSVC, Poly), and scalers (StandardScaler, RobustScaler).
Saves artifacts to output/phase9/agent1_svm/.
"""

import sys
sys.path.append('scripts')
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import StandardScaler, RobustScaler
from phase9_engine import (
    load_phase9_dataset,
    evaluate_logo_model,
    FEATS_CHAMPION8,
    FEATS_CAUSAL9,
    PHASE9_DIR
)

OUT_DIR = PHASE9_DIR / "agent1_svm"

def main():
    print("=" * 70)
    print("PHASE 9 - AGENT 1: ADVANCED SVM OPTIMIZATION")
    print("=" * 70)
    
    df, y, groups, classes, cls2idx, idx2cls = load_phase9_dataset()
    X8 = df[FEATS_CHAMPION8].values.astype(float)
    X9 = df[FEATS_CAUSAL9].values.astype(float)
    
    results = []
    
    # 1. C-parameter staged search on RBF SVM (C in [10, 20, 50, 75, 100, 150, 200])
    c_list = [10.0, 20.0, 50.0, 75.0, 100.0, 150.0, 200.0]
    for c in c_list:
        name = f"RBF SVM (C={c}, gamma=scale, balanced, StandardScaler)"
        print(f"Evaluating {name}...")
        res = evaluate_logo_model(
            X8, y, groups,
            model_fn=lambda c_val=c: SVC(C=c_val, kernel="rbf", gamma="scale", class_weight="balanced", max_iter=4000, random_state=42),
            scaler_cls=StandardScaler,
            save_dir=OUT_DIR,
            save_prefix=f"svm_rbf_c_{str(c).replace('.', '_')}"
        )
        res.update({
            "name": name,
            "family": "SVM",
            "kernel": "rbf",
            "C": c,
            "gamma": "scale",
            "scaler": "StandardScaler",
            "features": "Champion 8",
            "feature_count": 8
        })
        results.append(res)
        print(f"  -> Macro F1: {res['macro_f1']:.4f} | Bal Acc: {res['balanced_acc']:.4f} | Acc: {res['overall_acc']:.4f} | Time: {res['runtime_sec']}s")

    # 2. Gamma search at C=50 and C=100
    gamma_configs = [
        (50.0, 0.1), (50.0, 0.2), (50.0, 0.5), (50.0, "auto"),
        (100.0, 0.1), (100.0, 0.2), (100.0, "auto")
    ]
    for c_val, g_val in gamma_configs:
        name = f"RBF SVM (C={c_val}, gamma={g_val}, balanced, StandardScaler)"
        print(f"Evaluating {name}...")
        res = evaluate_logo_model(
            X8, y, groups,
            model_fn=lambda c=c_val, g=g_val: SVC(C=c, kernel="rbf", gamma=g, class_weight="balanced", max_iter=4000, random_state=42),
            scaler_cls=StandardScaler,
            save_dir=OUT_DIR,
            save_prefix=f"svm_rbf_c{int(c_val)}_g_{str(g_val).replace('.', '_')}"
        )
        res.update({
            "name": name,
            "family": "SVM",
            "kernel": "rbf",
            "C": c_val,
            "gamma": str(g_val),
            "scaler": "StandardScaler",
            "features": "Champion 8",
            "feature_count": 8
        })
        results.append(res)
        print(f"  -> Macro F1: {res['macro_f1']:.4f} | Bal Acc: {res['balanced_acc']:.4f} | Acc: {res['overall_acc']:.4f} | Time: {res['runtime_sec']}s")

    # 3. Kernel Exploration (LinearSVC & Poly)
    kernel_configs = [
        ("Linear SVM (C=10.0, balanced, LinearSVC)", lambda: LinearSVC(C=10.0, class_weight="balanced", max_iter=3000, random_state=42), "linear", 10.0, StandardScaler),
        ("Linear SVM (C=50.0, balanced, LinearSVC)", lambda: LinearSVC(C=50.0, class_weight="balanced", max_iter=3000, random_state=42), "linear", 50.0, StandardScaler),
        ("Poly SVM (degree=2, C=50.0, balanced)", lambda: SVC(C=50.0, kernel="poly", degree=2, class_weight="balanced", max_iter=2500, random_state=42), "poly", 50.0, StandardScaler),
    ]
    for name, fn, kern, c_val, sc in kernel_configs:
        print(f"Evaluating {name}...")
        res = evaluate_logo_model(
            X8, y, groups,
            model_fn=fn,
            scaler_cls=sc,
            save_dir=OUT_DIR,
            save_prefix=f"svm_{kern}_c{int(c_val)}"
        )
        res.update({
            "name": name,
            "family": f"SVM ({kern})",
            "kernel": kern,
            "C": c_val,
            "gamma": "scale",
            "scaler": "StandardScaler",
            "features": "Champion 8",
            "feature_count": 8
        })
        results.append(res)
        print(f"  -> Macro F1: {res['macro_f1']:.4f} | Bal Acc: {res['balanced_acc']:.4f} | Acc: {res['overall_acc']:.4f} | Time: {res['runtime_sec']}s")

    # 4. Scaler Comparison: RobustScaler at C=50 and C=100
    for c_val in [50.0, 100.0]:
        name = f"RBF SVM (C={c_val}, RobustScaler)"
        print(f"Evaluating {name}...")
        res = evaluate_logo_model(
            X8, y, groups,
            model_fn=lambda c=c_val: SVC(C=c, kernel="rbf", gamma="scale", class_weight="balanced", max_iter=4000, random_state=42),
            scaler_cls=RobustScaler,
            save_dir=OUT_DIR,
            save_prefix=f"svm_rbf_c{int(c_val)}_robust"
        )
        res.update({
            "name": name,
            "family": "SVM",
            "kernel": "rbf",
            "C": c_val,
            "gamma": "scale",
            "scaler": "RobustScaler",
            "features": "Champion 8",
            "feature_count": 8
        })
        results.append(res)
        print(f"  -> Macro F1: {res['macro_f1']:.4f} | Bal Acc: {res['balanced_acc']:.4f} | Acc: {res['overall_acc']:.4f} | Time: {res['runtime_sec']}s")

    # 5. RBF SVM Causal 9-Feature (+ early_5_is_bidir) at C=50
    print("Evaluating RBF SVM (C=50.0, Causal 9-Feature)...")
    res9 = evaluate_logo_model(
        X9, y, groups,
        model_fn=lambda: SVC(C=50.0, kernel="rbf", gamma="scale", class_weight="balanced", max_iter=4000, random_state=42),
        scaler_cls=StandardScaler,
        save_dir=OUT_DIR,
        save_prefix="svm_rbf_c50_causal9"
    )
    res9.update({
        "name": "RBF SVM (C=50.0, Causal 9-Feature, StandardScaler)",
        "family": "SVM",
        "kernel": "rbf",
        "C": 50.0,
        "gamma": "scale",
        "scaler": "StandardScaler",
        "features": "Causal 9",
        "feature_count": 9
    })
    results.append(res9)
    print(f"  -> Macro F1: {res9['macro_f1']:.4f} | Bal Acc: {res9['balanced_acc']:.4f} | Acc: {res9['overall_acc']:.4f} | Time: {res9['runtime_sec']}s")

    # Save summary table & JSON
    df_res = pd.DataFrame([{
        "Model": r["name"],
        "Family": r["family"],
        "C": r["C"],
        "Gamma": r["gamma"],
        "Scaler": r["scaler"],
        "Macro_F1": r["macro_f1"],
        "Balanced_Accuracy": r["balanced_acc"],
        "Accuracy": r["overall_acc"],
        "Bulk_Data_Recall": r["per_class_rec"][0],
        "Real_Time_Recall": r["per_class_rec"][1],
        "Streaming_Recall": r["per_class_rec"][2],
        "Runtime_Sec": r["runtime_sec"]
    } for r in results]).sort_values("Macro_F1", ascending=False)
    
    csv_path = OUT_DIR / "svm_comparison.csv"
    df_res.to_csv(csv_path, index=False)
    
    json_path = OUT_DIR / "agent1_svm_results.json"
    with open(json_path, "w") as fp:
        json.dump(results, fp, indent=2)
        
    print(f"\n[DONE] Agent 1 completed {len(results)} SVM experiments.")
    print(f"Saved results to: {csv_path} and {json_path}")

if __name__ == "__main__":
    main()
