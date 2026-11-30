#!/usr/bin/env python3
"""
scripts/phase9_agent2_trees.py
PHASE 9 - AGENT 2: BOOSTING AND TREE MODELS BENCHMARK
Evaluates CatBoost, LightGBM, XGBoost, HistGBDT, Random Forest, and Extra Trees.
Saves artifacts to output/phase9/agent2_tree_models/.
"""

import sys
sys.path.append('scripts')
import json
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier
)
from phase9_engine import (
    load_phase9_dataset,
    evaluate_logo_model,
    bulk_boost_weights,
    FEATS_CHAMPION8,
    FEATS_CAUSAL9,
    PHASE9_DIR
)

OUT_DIR = PHASE9_DIR / "agent2_tree_models"

def main():
    print("=" * 70)
    print("PHASE 9 - AGENT 2: TREE-BASED MODELS OPTIMIZATION")
    print("=" * 70)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    df, y, groups, classes, cls2idx, idx2cls = load_phase9_dataset()
    X8 = df[FEATS_CHAMPION8].values.astype(float)
    X9 = df[FEATS_CAUSAL9].values.astype(float)
    
    results = []
    
    tree_configs = [
        # 1. LightGBM variants
        ("LightGBM Tuned (Depth 5, Leaves 20, Bulk 1.15x)",
         lambda: LGBMClassifier(max_depth=5, num_leaves=20, n_estimators=100, learning_rate=0.08, random_state=42, n_jobs=2, verbose=-1),
         X8, "LightGBM", FEATS_CHAMPION8, lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15), "lgbm_tuned"),
        ("LightGBM Deeper (Depth 7, Leaves 35, Bulk 1.15x)",
         lambda: LGBMClassifier(max_depth=7, num_leaves=35, n_estimators=120, learning_rate=0.06, reg_alpha=0.2, reg_lambda=1.5, random_state=42, n_jobs=2, verbose=-1),
         X8, "LightGBM", FEATS_CHAMPION8, lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15), "lgbm_deep"),
        ("LightGBM Causal 9-Feature (Depth 5, Leaves 20)",
         lambda: LGBMClassifier(max_depth=5, num_leaves=20, n_estimators=100, learning_rate=0.08, random_state=42, n_jobs=2, verbose=-1),
         X9, "LightGBM", FEATS_CAUSAL9, lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15), "lgbm_causal9"),

        # 2. CatBoost variants
        ("CatBoost Default (Depth 6, Iter 500, Bulk 1.15x)",
         lambda: CatBoostClassifier(depth=6, iterations=500, verbose=0, random_seed=42),
         X8, "CatBoost", FEATS_CHAMPION8, lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15), "catboost_default"),
        ("CatBoost Regularized (Depth 5, Iter 350, l2=5.0, Bulk 1.15x)",
         lambda: CatBoostClassifier(depth=5, iterations=350, l2_leaf_reg=5.0, verbose=0, random_seed=42),
         X8, "CatBoost", FEATS_CHAMPION8, lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15), "catboost_reg"),

        # 3. XGBoost variants
        ("XGBoost CFG-D Optimal (Depth 5, lr 0.08, Bulk 1.15x)",
         lambda: XGBClassifier(max_depth=5, learning_rate=0.08, n_estimators=100, min_child_weight=2, reg_alpha=0.1, reg_lambda=1.5, random_state=42, n_jobs=2, eval_metric="mlogloss"),
         X8, "XGBoost", FEATS_CHAMPION8, lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15), "xgb_cfg_d"),
        ("XGBoost Subsampled (Depth 4, subsample 0.8, Bulk 1.15x)",
         lambda: XGBClassifier(max_depth=4, learning_rate=0.07, n_estimators=120, subsample=0.8, colsample_bytree=0.85, reg_lambda=2.0, random_state=42, n_jobs=2, eval_metric="mlogloss"),
         X8, "XGBoost", FEATS_CHAMPION8, lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15), "xgb_subsample"),

        # 4. HistGradientBoosting variants
        ("HistGBDT Baseline (max_iter 100, Bulk 1.15x)",
         lambda: HistGradientBoostingClassifier(max_iter=100, random_state=42),
         X8, "HistGBDT", FEATS_CHAMPION8, lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15), "histgbdt_default"),
        ("HistGBDT Regularized (iter 150, depth 4, l2=2.0, Bulk 1.15x)",
         lambda: HistGradientBoostingClassifier(max_iter=150, max_depth=4, l2_regularization=2.0, random_state=42),
         X8, "HistGBDT", FEATS_CHAMPION8, lambda y_tr, num_classes=3: bulk_boost_weights(y_tr, num_classes, boost=1.15), "histgbdt_reg"),

        # 5. Random Forest & Extra Trees
        ("Random Forest (200 trees, depth 10, balanced)",
         lambda: RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=2),
         X8, "RandomForest", FEATS_CHAMPION8, None, "rf_reg"),
        ("Extra Trees (200 trees, depth 10, balanced)",
         lambda: ExtraTreesClassifier(n_estimators=200, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=2),
         X8, "ExtraTrees", FEATS_CHAMPION8, None, "et_reg"),
    ]
    
    for name, model_factory, feat_mat, family, feat_names, w_fn, prefix in tree_configs:
        print(f"Evaluating {name}...")
        res = evaluate_logo_model(
            feat_mat, y, groups,
            model_fn=model_factory,
            weight_fn=w_fn,
            scaler_cls=None,
            save_dir=OUT_DIR,
            save_prefix=prefix
        )
        res.update({
            "name": name,
            "family": family,
            "features": "Champion 8" if len(feat_names) == 8 else "Causal 9",
            "feature_count": len(feat_names)
        })
        results.append(res)
        print(f"  -> Macro F1: {res['macro_f1']:.4f} | Bal Acc: {res['balanced_acc']:.4f} | Acc: {res['overall_acc']:.4f} | Time: {res['runtime_sec']}s")

    df_res = pd.DataFrame([{
        "Model": r["name"],
        "Family": r["family"],
        "Features": r["features"],
        "Macro_F1": r["macro_f1"],
        "Balanced_Accuracy": r["balanced_acc"],
        "Accuracy": r["overall_acc"],
        "Bulk_Data_Recall": r["per_class_rec"][0],
        "Real_Time_Recall": r["per_class_rec"][1],
        "Streaming_Recall": r["per_class_rec"][2],
        "Runtime_Sec": r["runtime_sec"]
    } for r in results]).sort_values("Macro_F1", ascending=False)
    
    csv_path = OUT_DIR / "tree_models_comparison.csv"
    df_res.to_csv(csv_path, index=False)
    
    json_path = OUT_DIR / "agent2_tree_results.json"
    with open(json_path, "w") as fp:
        json.dump(results, fp, indent=2)
        
    print(f"\n[DONE] Agent 2 completed {len(results)} tree model experiments.")
    print(f"Saved results to: {csv_path} and {json_path}")

if __name__ == "__main__":
    main()
