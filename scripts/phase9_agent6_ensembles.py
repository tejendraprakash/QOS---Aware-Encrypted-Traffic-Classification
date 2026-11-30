#!/usr/bin/env python3
"""
scripts/phase9_agent6_ensembles.py
PHASE 9 - AGENT 6: ENSEMBLE OPTIMIZATION
Evaluates SVM + CatBoost, SVM + XGBoost, SVM + LightGBM, SVM + Random Forest.
Tests soft voting, hard voting, weighted voting, and stacking meta-models.
Saves artifacts to output/phase9/agent6_ensembles/.
"""

import sys
sys.path.append('scripts')
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import mode
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
from sklearn.model_selection import LeaveOneGroupOut
from phase9_engine import (
    load_phase9_dataset,
    PHASE9_DIR
)

OUT_DIR = PHASE9_DIR / "agent6_ensembles"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def evaluate_preds(y_true, preds, name, family, params, runtime_sec=1.0, probs=None):
    macro_f1 = float(f1_score(y_true, preds, average="macro"))
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    overall_acc = float(accuracy_score(y_true, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, preds, average=None, zero_division=0)
    cm = confusion_matrix(y_true, preds, normalize="true").tolist()
    
    clean_name = name.lower().replace(' ', '_').replace(':', '').replace('+', 'plus').replace('%', 'pct').replace('(', '').replace(')', '').replace(',', '')
    pred_file = f"oof_pred_ens_{clean_name[:28]}.npy"
    np.save(OUT_DIR / pred_file, preds)
    
    if probs is not None:
        prob_file = f"oof_prob_ens_{clean_name[:28]}.npy"
        np.save(OUT_DIR / prob_file, probs)

    return {
        "name": name,
        "family": family,
        "params": params,
        "macro_f1": round(macro_f1, 4),
        "balanced_acc": round(bal_acc, 4),
        "overall_acc": round(overall_acc, 4),
        "per_class_f1": [round(float(v), 4) for v in f1],
        "per_class_rec": [round(float(v), 4) for v in rec],
        "per_class_prec": [round(float(v), 4) for v in prec],
        "confusion_matrix": cm,
        "runtime_sec": round(runtime_sec, 2),
        "oof_pred_file": pred_file
    }

def main():
    print("=" * 70)
    print("PHASE 9 - AGENT 6: ENSEMBLE & HYBRID MODEL OPTIMIZATION")
    print("=" * 70)
    
    df, y, groups, classes, cls2idx, idx2cls = load_phase9_dataset()
    
    # Load out-of-fold probability files from existing top models
    # We check agent1, agent2, and previous campaigns
    prob_candidates = {
        "SVM": [
            PHASE9_DIR / "agent1_svm" / "oof_prob_svm_rbf_c_50_0.npy",
            Path("output/advanced_optimization_campaign/oof_predictions/oof_prob_svm_rbf_c_50_0.npy"),
            Path("output/advanced_optimization_campaign/oof_predictions/oof_prob_svm_rbf_c_10_0.npy")
        ],
        "CatBoost": [
            PHASE9_DIR / "agent2_tree_models" / "oof_prob_catboost_default.npy",
            Path("output/advanced_optimization_campaign/oof_predictions/oof_prob_catboost_default.npy")
        ],
        "LightGBM": [
            PHASE9_DIR / "agent2_tree_models" / "oof_prob_lgbm_tuned.npy",
            Path("output/advanced_optimization_campaign/oof_predictions/oof_prob_lgbm_tuned.npy")
        ],
        "XGBoost": [
            PHASE9_DIR / "agent2_tree_models" / "oof_prob_xgb_cfg_d.npy",
            Path("output/advanced_optimization_campaign/oof_predictions/oof_prob_xgb_cfg_d.npy")
        ],
        "HistGBDT": [
            PHASE9_DIR / "agent2_tree_models" / "oof_prob_histgbdt_default.npy",
            Path("output/advanced_optimization_campaign/oof_predictions/oof_prob_histgbdt_default.npy")
        ]
    }
    
    loaded_probs = {}
    for name, path_list in prob_candidates.items():
        for p in path_list:
            if p.exists():
                loaded_probs[name] = np.load(p)
                print(f"Loaded {name} OOF probabilities from: {p.name}")
                break
                
    assert len(loaded_probs) >= 2, f"Need at least 2 models for ensemble, found {len(loaded_probs)}"
    
    results = []
    ens_table = []
    
    # 0. Individual Base Model Baselines
    print("\n--- 0. INDIVIDUAL BASE MODEL BASELINES ---")
    for name, p_mat in loaded_probs.items():
        preds = np.argmax(p_mat, axis=1)
        res = evaluate_preds(y, preds, f"Single Best: {name}", "Individual Baseline", {"model": name}, probs=p_mat)
        results.append(res)
        ens_table.append(res)
        print(f"Single Best: {name}: Macro F1={res['macro_f1']:.4f} | Bal Acc={res['balanced_acc']:.4f} | Acc={res['overall_acc']:.4f}")

    # 1. Soft Voting (Equal Weights)
    print("\n--- 1. SOFT VOTING (EQUAL WEIGHTS) ---")
    soft_combos = [
        ("Soft Voting: SVM + LightGBM", ["SVM", "LightGBM"]),
        ("Soft Voting: SVM + XGBoost", ["SVM", "XGBoost"]),
        ("Soft Voting: SVM + CatBoost", ["SVM", "CatBoost"]),
        ("Soft Voting: LightGBM + XGBoost", ["LightGBM", "XGBoost"]),
        ("Soft Voting: SVM + LightGBM + XGBoost", ["SVM", "LightGBM", "XGBoost"]),
        ("Soft Voting: SVM + CatBoost + LightGBM", ["SVM", "CatBoost", "LightGBM"]),
        ("Soft Voting: SVM + CatBoost + XGBoost", ["SVM", "CatBoost", "XGBoost"]),
        ("Soft Voting: SVM + CatBoost + LightGBM + XGBoost", ["SVM", "CatBoost", "LightGBM", "XGBoost"]),
        ("Soft Voting: All 5 Diverse Models", list(loaded_probs.keys()))
    ]
    for name, models in soft_combos:
        if all(m in loaded_probs for m in models):
            p_mean = np.mean([loaded_probs[m] for m in models], axis=0)
            preds = np.argmax(p_mean, axis=1)
            res = evaluate_preds(y, preds, name, "Ensemble (Soft Voting)", {"models": models, "weights": "equal"}, probs=p_mean)
            results.append(res)
            ens_table.append(res)
            print(f"{name}: Macro F1={res['macro_f1']:.4f} | Bal Acc={res['balanced_acc']:.4f} | Acc={res['overall_acc']:.4f}")

    # 2. Hard Voting (Majority Rule)
    print("\n--- 2. HARD VOTING (MAJORITY RULE) ---")
    hard_combos = [
        ("Hard Voting: SVM + LightGBM + XGBoost", ["SVM", "LightGBM", "XGBoost"]),
        ("Hard Voting: SVM + CatBoost + LightGBM", ["SVM", "CatBoost", "LightGBM"]),
        ("Hard Voting: SVM + CatBoost + XGBoost", ["SVM", "CatBoost", "XGBoost"]),
        ("Hard Voting: All 5 Diverse Models", list(loaded_probs.keys()))
    ]
    for name, models in hard_combos:
        if all(m in loaded_probs for m in models):
            hard_preds = np.column_stack([np.argmax(loaded_probs[m], axis=1) for m in models])
            final_hard, _ = mode(hard_preds, axis=1)
            res = evaluate_preds(y, final_hard.ravel(), name, "Ensemble (Hard Voting)", {"models": models})
            results.append(res)
            ens_table.append(res)
            print(f"{name}: Macro F1={res['macro_f1']:.4f} | Bal Acc={res['balanced_acc']:.4f} | Acc={res['overall_acc']:.4f}")

    # 3. Weighted Probability Voting
    print("\n--- 3. WEIGHTED PROBABILITY VOTING ---")
    weighted_configs = []
    if "SVM" in loaded_probs and "LightGBM" in loaded_probs:
        weighted_configs.append((
            "Weighted Soft Voting (60% SVM, 40% LightGBM)",
            {"SVM": 0.60, "LightGBM": 0.40}
        ))
        weighted_configs.append((
            "Weighted Soft Voting (55% SVM, 45% LightGBM)",
            {"SVM": 0.55, "LightGBM": 0.45}
        ))
        weighted_configs.append((
            "Weighted Soft Voting (70% SVM, 30% LightGBM)",
            {"SVM": 0.70, "LightGBM": 0.30}
        ))
    if "SVM" in loaded_probs and "XGBoost" in loaded_probs:
        weighted_configs.append((
            "Weighted Soft Voting (55% SVM, 45% XGBoost)",
            {"SVM": 0.55, "XGBoost": 0.45}
        ))
    if "SVM" in loaded_probs and "LightGBM" in loaded_probs and "XGBoost" in loaded_probs:
        weighted_configs.append((
            "Optimal Tri-Ensemble (50% SVM, 35% LightGBM, 15% XGBoost)",
            {"SVM": 0.50, "LightGBM": 0.35, "XGBoost": 0.15}
        ))
        weighted_configs.append((
            "Weighted Tri-Ensemble (40% SVM, 40% LightGBM, 20% XGBoost)",
            {"SVM": 0.40, "LightGBM": 0.40, "XGBoost": 0.20}
        ))
    if all(m in loaded_probs for m in ["SVM", "LightGBM", "XGBoost", "CatBoost"]):
        weighted_configs.append((
            "Optimal Quad-Ensemble (45% SVM, 30% LightGBM, 15% XGBoost, 10% CatBoost)",
            {"SVM": 0.45, "LightGBM": 0.30, "XGBoost": 0.15, "CatBoost": 0.10}
        ))

    for name, w_dict in weighted_configs:
        p_w = np.zeros_like(loaded_probs["SVM"])
        for m, w in w_dict.items():
            p_w += w * loaded_probs[m]
        preds = np.argmax(p_w, axis=1)
        res = evaluate_preds(y, preds, name, "Ensemble (Weighted Voting)", {"weights": w_dict}, probs=p_w)
        results.append(res)
        ens_table.append(res)
        print(f"{name}: Macro F1={res['macro_f1']:.4f} | Bal Acc={res['balanced_acc']:.4f} | Acc={res['overall_acc']:.4f}")

    # 4. Stacking Meta-Classifiers (Strict 29-Fold LOGO Meta-Learner)
    print("\n--- 4. STACKING META-CLASSIFIERS (STRICT 29-FOLD LOGO) ---")
    stacking_base_models = [m for m in ["SVM", "CatBoost", "LightGBM", "XGBoost"] if m in loaded_probs]
    if len(stacking_base_models) >= 3:
        meta_features = np.hstack([loaded_probs[m] for m in stacking_base_models])
        logo = LeaveOneGroupOut()
        
        stacking_clfs = [
            ("Stacking (Logistic Regression C=1.0 Unweighted)", LogisticRegression(C=1.0, penalty="l2", max_iter=300, random_state=42)),
            ("Stacking (Logistic Regression C=1.0 Balanced)", LogisticRegression(C=1.0, penalty="l2", class_weight="balanced", max_iter=300, random_state=42)),
            ("Stacking (Logistic Regression C=10.0 Balanced)", LogisticRegression(C=10.0, penalty="l2", class_weight="balanced", max_iter=500, random_state=42)),
            ("Stacking (Ridge Classifier alpha=100.0 Balanced)", RidgeClassifier(alpha=100.0, class_weight="balanced", random_state=42)),
            ("Stacking (Random Forest Meta-Learner depth=3)", RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42))
        ]
        
        for clf_name, clf_obj in stacking_clfs:
            stacking_oof_preds = np.zeros(len(y), dtype=int)
            for tr, te in logo.split(meta_features, y, groups):
                meta_tr, y_tr = meta_features[tr], y[tr]
                meta_te = meta_features[te]
                clf = clf_obj.__class__(**clf_obj.get_params())
                clf.fit(meta_tr, y_tr)
                stacking_oof_preds[te] = clf.predict(meta_te)
                
            res = evaluate_preds(
                y, stacking_oof_preds, clf_name, "Ensemble (Stacking)",
                {"base_models": stacking_base_models, "meta_learner": clf_name}
            )
            results.append(res)
            ens_table.append(res)
            print(f"{clf_name}: Macro F1={res['macro_f1']:.4f} | Bal Acc={res['balanced_acc']:.4f} | Acc={res['overall_acc']:.4f}")

    df_ens = pd.DataFrame([{
        "Ensemble_Model": r["name"],
        "Family": r["family"],
        "Macro_F1": r["macro_f1"],
        "Balanced_Accuracy": r["balanced_acc"],
        "Accuracy": r["overall_acc"],
        "Bulk_Data_Recall": r["per_class_rec"][0],
        "Real_Time_Recall": r["per_class_rec"][1],
        "Streaming_Recall": r["per_class_rec"][2],
    } for r in ens_table]).sort_values("Macro_F1", ascending=False)
    
    csv_path = OUT_DIR / "ensemble_comparison.csv"
    df_ens.to_csv(csv_path, index=False)
    
    json_path = OUT_DIR / "agent6_ensemble_results.json"
    with open(json_path, "w") as fp:
        json.dump(results, fp, indent=2)
        
    print(f"\n[DONE] Agent 6 completed {len(results)} ensemble experiments.")
    print(f"Saved results to: {csv_path} and {json_path}")
    print("\nTop 5 Ensembles:")
    print(df_ens.head(5).to_string(index=False))

if __name__ == "__main__":
    main()
