#!/usr/bin/env python3
"""
scripts/phase9_agent5_horizons.py
PHASE 9 - AGENT 5: HORIZON OPTIMIZATION
Evaluates classification performance across packet observation horizons:
Early-5 vs Early-10 vs Early-15 vs Early-20.
Saves artifacts to output/phase9/agent5_horizons/.
"""

import sys
sys.path.append('scripts')
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from phase9_engine import (
    load_phase9_dataset,
    evaluate_logo_model,
    get_horizon_features,
    bulk_boost_weights,
    PHASE9_DIR
)

OUT_DIR = PHASE9_DIR / "agent5_horizons"

def main():
    print("=" * 70)
    print("PHASE 9 - AGENT 5: PACKET HORIZON OPTIMIZATION (Early-5 to Early-20)")
    print("=" * 70)
    
    df, y, groups, classes, cls2idx, idx2cls = load_phase9_dataset()
    horizons = [5, 10, 15, 20]
    
    results = []
    horizon_rows = []
    
    for h in horizons:
        feat_cols = get_horizon_features(h)
        X_h = df[feat_cols].values.astype(float)
        
        # 1. RBF SVM (C=50.0, balanced)
        svm_name = f"RBF SVM (C=50) - Early-{h}"
        print(f"\nEvaluating {svm_name} ({len(feat_cols)} feats)...")
        res_svm = evaluate_logo_model(
            X_h, y, groups,
            model_fn=lambda: SVC(C=50.0, kernel="rbf", gamma="scale", class_weight="balanced", max_iter=4000, random_state=42),
            scaler_cls=StandardScaler,
            save_dir=OUT_DIR,
            save_prefix=f"svm_horizon_{h}"
        )
        res_svm.update({
            "name": svm_name,
            "horizon": h,
            "family": "SVM",
            "features": feat_cols
        })
        results.append(res_svm)
        print(f"  -> Macro F1: {res_svm['macro_f1']:.4f} | Bal Acc: {res_svm['balanced_acc']:.4f} | Acc: {res_svm['overall_acc']:.4f} | RT Rec: {res_svm['per_class_rec'][1]:.4f}")
        
        # 2. XGBoost (Bulk 1.15x)
        xgb_name = f"XGBoost CFG-D - Early-{h}"
        print(f"Evaluating {xgb_name} ({len(feat_cols)} feats)...")
        res_xgb = evaluate_logo_model(
            X_h, y, groups,
            model_fn=lambda: XGBClassifier(max_depth=5, learning_rate=0.08, n_estimators=100, min_child_weight=2, reg_alpha=0.1, reg_lambda=1.5, random_state=42, n_jobs=2, eval_metric="mlogloss"),
            weight_fn=lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15),
            scaler_cls=None,
            save_dir=OUT_DIR,
            save_prefix=f"xgb_horizon_{h}"
        )
        res_xgb.update({
            "name": xgb_name,
            "horizon": h,
            "family": "XGBoost",
            "features": feat_cols
        })
        results.append(res_xgb)
        print(f"  -> Macro F1: {res_xgb['macro_f1']:.4f} | Bal Acc: {res_xgb['balanced_acc']:.4f} | Acc: {res_xgb['overall_acc']:.4f} | RT Rec: {res_xgb['per_class_rec'][1]:.4f}")
        
        # Empirical median latency at this horizon
        dur_col = f"early_{h}_duration"
        median_dur_ms = round(float(df[dur_col].median() * 1000.0), 2)
        p95_dur_ms = round(float(np.percentile(df[dur_col], 95) * 1000.0), 2)
        
        horizon_rows.append({
            "Horizon": f"Early-{h}",
            "Packets": h,
            "Median_Duration_ms": median_dur_ms,
            "P95_Duration_ms": p95_dur_ms,
            "SVM_Macro_F1": res_svm["macro_f1"],
            "SVM_Bal_Acc": res_svm["balanced_acc"],
            "SVM_Accuracy": res_svm["overall_acc"],
            "SVM_RT_Recall": res_svm["per_class_rec"][1],
            "SVM_Bulk_Recall": res_svm["per_class_rec"][0],
            "SVM_Streaming_Recall": res_svm["per_class_rec"][2],
            "XGB_Macro_F1": res_xgb["macro_f1"],
            "XGB_Bal_Acc": res_xgb["balanced_acc"],
            "XGB_Accuracy": res_xgb["overall_acc"],
        })
        
    df_hor = pd.DataFrame(horizon_rows)
    hor_csv = OUT_DIR / "horizon_comparison.csv"
    df_hor.to_csv(hor_csv, index=False)
    
    json_path = OUT_DIR / "agent5_horizon_results.json"
    with open(json_path, "w") as fp:
        json.dump(results, fp, indent=2)
        
    # Generate tradeoff report markdown
    tradeoff_md = f"""# Early Horizon Tradeoff Analysis: Early-5 to Early-20

## 1. Classification Performance vs. Observation Latency

| Horizon | Observed Packets | Median Flow Duration | P95 Flow Duration | SVM Accuracy | SVM Balanced Acc | SVM Macro F1 | SVM Real-Time Recall |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in horizon_rows:
        tradeoff_md += f"| **{r['Horizon']}** | {r['Packets']} pkts | {r['Median_Duration_ms']} ms | {r['P95_Duration_ms']} ms | **{r['SVM_Accuracy']*100:.2f}%** | {r['SVM_Bal_Acc']*100:.2f}% | **{r['SVM_Macro_F1']:.4f}** | {r['SVM_RT_Recall']*100:.2f}% |\n"

    tradeoff_md += f"""
---

## 2. Key Scientific Findings on Decision Horizons

1. **Information Gain Beyond Handshakes:**
   - In Early-5, connections are dominated by initial cryptographic handshakes.
   - At Early-10, Early-15, and Early-20, post-handshake payload dynamics (e.g. continuous isochronous VoIP frames vs bursty video segment buffers) begin to manifest.
2. **QoS Enforcement Latency Tradeoff:**
   - Early-5 makes decisions within median **{horizon_rows[0]['Median_Duration_ms']} ms**, enabling immediate line-rate hardware queue mapping before buffers fill.
   - Early-20 delays queue assignment until median **{horizon_rows[-1]['Median_Duration_ms']} ms**, which risks initial packet queue misplacement for high-priority Real-Time flows.
"""
    with open(OUT_DIR / "horizon_tradeoff_report.md", "w") as fp:
        fp.write(tradeoff_md)
        
    print(f"\n[DONE] Agent 5 completed {len(results)} horizon experiments.")
    print(f"Saved results to: {hor_csv} and {json_path}")

if __name__ == "__main__":
    main()
