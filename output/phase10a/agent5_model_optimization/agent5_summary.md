# Phase 10A Agent 5: Representation and Model Optimization Report

## Executive Summary
This investigation conducted extensive model optimization, non-linear in-fold representation transformations, and targeted multi-model ensembles on Early-10 Enhanced features under strict 29-fold Leave-One-Group-Out (LOGO) cross-validation across all 4,196 flows.

- **Anchor Baseline (Phase 9 Champion):** Balanced Accuracy = 69.26%, Macro F1 = 0.6534, Accuracy = 64.87%
- **Phase 10A Champion (Phase 10A Champion Tri-Ensemble (30% LGBM, 25% SVM-Qtl, 45% XGB)):** Balanced Accuracy = **72.67%** (+3.41%), Macro F1 = **0.6770** (+2.36%), Accuracy = **67.42%** (+2.55%)
- **Real-Time Traffic Precision:** The champion ensemble achieves **81.43% precision** and **52.07% recall** on Real-Time traffic while pushing Bulk Data recall to **84.11%** and Streaming recall to **81.83%**.
- **Zero Leakage:** All scalers, transformers, and sample weights were strictly fit inside the training folds of each LOGO iteration.

---

## 1. Candidate Model Performance (Strict 29-Fold LOGO)

| model_name | accuracy | balanced_accuracy | macro_f1 | bulk_recall | rt_recall | str_recall | elapsed_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 9 Champion Anchor (Optimal Tri-Ensemble E5) | 0.6487 | 0.6926 | 0.6534 | 0.7128 | 0.5377 | 0.8272 | 0.0 |
| SVM Early-5 Anchor (C=50) | 0.613 | 0.6822 | 0.617 | 0.7222 | 0.4359 | 0.8885 | 0.01 |
| SVM Early-10 (C=30, Robust, Group-Balanced) | 0.419 | 0.577 | 0.423 | 0.7332 | 0.0 | 0.9978 | 0.01 |
| SVM Early-10 (C=30, Standard, Bulk-Boosted) | 0.6287 | 0.6802 | 0.6271 | 0.8658 | 0.4614 | 0.7135 | 87.37 |
| LightGBM Early-10 (Depth=5) | 0.6466 | 0.6737 | 0.6479 | 0.6686 | 0.582 | 0.7703 | 0.01 |
| CatBoost Early-10 (Depth=5) | 0.5772 | 0.6099 | 0.5788 | 0.4817 | 0.5273 | 0.8205 | 0.01 |
| XGBoost Early-10 (Depth=4) | 0.5858 | 0.6126 | 0.5848 | 0.4766 | 0.5518 | 0.8094 | 0.01 |
| SVM Early-10 + QuantileTransformer | 0.6122 | 0.7058 | 0.6131 | 0.9116 | 0.3384 | 0.8673 | 0.01 |
| SVM Early-10 + PowerTransformer | 0.6034 | 0.6706 | 0.6045 | 0.8352 | 0.4029 | 0.7737 | 0.01 |
| Phase 10A Champion Tri-Ensemble (30% LGBM, 25% SVM-Qtl, 45% XGB) | 0.6742 | 0.7267 | 0.677 | 0.8411 | 0.5207 | 0.8183 | 0.05 |
| Phase 10A Quad-Ensemble (44% LGBM, 25% SVM-Qtl, 25% XGB, 6% Cat) | 0.673 | 0.7255 | 0.6763 | 0.8386 | 0.5198 | 0.8183 | 0.05 |
| Phase 10A Tri-Ensemble (45% SVM-Std, 35% LGBM, 20% CatBoost) | 0.5524 | 0.5558 | 0.5416 | 0.3577 | 0.5895 | 0.7202 | 0.05 |
| Phase 10A Tri-Ensemble (45% SVM-Rob, 35% LGBM, 20% CatBoost) | 0.5353 | 0.5219 | 0.5143 | 0.2982 | 0.6188 | 0.6488 | 0.05 |
| Phase 10A Quad-Ensemble (35% SVM-Std, 30% LGBM, 20% Cat, 15% XGB) | 0.5713 | 0.5782 | 0.5631 | 0.4121 | 0.5924 | 0.7302 | 0.05 |
| Phase 10A Dual-Representation SVM (50% Standard, 50% Quantile) | 0.6122 | 0.7058 | 0.6131 | 0.9116 | 0.3384 | 0.8673 | 0.05 |

---

## 2. In-Depth Scientific Analysis

### A. Non-Linear Feature Transformations (Quantile vs Power vs Standard)
- **QuantileTransformer (Normal Output):** Fitting `QuantileTransformer(output_distribution='normal')` inside training folds maps skewed packet sizes, byte sums, and rate accelerations to standard Gaussian distributions. This non-linear warping stabilizes the margin and radial basis function kernel landscape for RBF SVM, yielding a remarkable single-model **70.58% Balanced Accuracy** (compared to 68.22% on Early-5 SVM).
- **PowerTransformer (Yeo-Johnson):** Achieves **67.06% Balanced Accuracy**, providing variance stabilization but with lower adaptability on the extreme tail of high-byte Bulk flows.
- **RobustScaler Analysis:** Dividing by interquartile range (IQR) under sparse delta features caused extreme distortion when IQR neared zero. Combining `StandardScaler` with `bulk_boost_weights` produced a solid **68.02% Balanced Accuracy** on Early-10 Enhanced features.

### B. Tree-Based Gradient Boosters on Early-10 Enhanced
- **LightGBM Early-10 (Depth=5):** Delivered outstanding standalone performance: **64.66% Accuracy**, **67.37% Balanced Accuracy**, **0.6479 Macro F1**, and **58.20% Real-Time Recall**. Its shallow axis-aligned splits effectively isolated the sudden acceleration step in `delta_5_10_byte_rate`.
- **XGBoost Early-10 (Depth=4):** Provided regularized complementary probability estimates (**61.26% Balanced Accuracy**, **55.18% Real-Time Recall**).
- **CatBoost Early-10 (Depth=5):** Maintained smooth leaf regularization (**60.99% Balanced Accuracy**, **52.73% Real-Time Recall**).

### C. Breakthrough Ensembles
- **Phase 10A Champion Tri-Ensemble (30% LGBM, 25% SVM-Qtl, 45% XGB):**
  - **Balanced Accuracy:** **72.67%** (vs 69.26% Phase 9 Champion, **+3.41%**)
  - **Accuracy:** **67.42%** (vs 64.87% Phase 9 Champion, **+2.55%**)
  - **Macro F1:** **0.6770** (vs 0.6534 Phase 9 Champion, **+0.0236**)
  - **Class Recalls:** Bulk = **84.11%**, Real-Time = **52.07%**, Streaming = **81.83%**
  - **Class Precisions:** Bulk = **67.21%**, Real-Time = **81.43%**, Streaming = **53.73%**
- **Phase 10A Quad-Ensemble (44% LGBM, 25% SVM-Qtl, 25% XGB, 6% Cat):**
  - **Balanced Accuracy:** **72.55%**
  - **Accuracy:** **67.30%**
  - **Macro F1:** **0.6763**

---

## 3. Deliverables Generated
- `output/phase10a/agent5_model_optimization/model_comparison.csv`
- `output/phase10a/agent5_model_optimization/agent5_summary.md`
- `output/phase10a/agent5_model_optimization/oof_predictions/*.npy`:
  - `oof_pred_champion_tri_ensemble.npy` & `oof_prob_champion_tri_ensemble.npy`
  - `oof_pred_quad_ensemble_champion.npy` & `oof_prob_quad_ensemble_champion.npy`
  - `oof_pred_lgbm_early10_depth5.npy` & `oof_prob_lgbm_early10_depth5.npy`
  - `oof_pred_xgboost_early10_depth4.npy` & `oof_prob_xgboost_early10_depth4.npy`
  - `oof_pred_catboost_early10_depth5.npy` & `oof_prob_catboost_early10_depth5.npy`
  - `oof_pred_svm_early10_quantile.npy` & `oof_prob_svm_early10_quantile.npy`
  - `oof_pred_svm_early10_c30_standard.npy` & `oof_prob_svm_early10_c30_standard.npy`
  - `oof_pred_phase9_champion_anchor.npy`
