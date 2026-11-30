# Phase 10A Agent 3: Sequence Model Evaluation Summary

## 1. Executive Overview & Sequence Model Architecture
Under Phase 10A, Agent 3 evaluated lightweight sequence-based architectures over 4 packet horizon slices:
- **Temporal Slices:** [1-5], [6-10], [11-15], [16-20] packets.
- **Slice Feature Vector (5 per slice, 20 total):** `bytes`, `duration`, `avg_size`, `fwd_ratio`, `byte_rate`.
- **Architectures Tested:**
  1. **Sequence MLP:** Fully connected network on flattened temporal slices (32 -> 16 units) with dropout.
  2. **1D CNN:** 1D Temporal convolution (kernel size 2, 16 filters) with adaptive pooling over horizon transitions.
  3. **Small GRU:** Gated Recurrent Unit (hidden dimension 16) capturing dynamic burst and pacing transitions.
- **Validation Protocol:** Strict 29-Fold Leave-One-Group-Out (LOGO) cross-validation across all 4,196 flows with zero test-fold leakage (in-fold scaling & sample weighting).

## 2. Sequence Model Performance (Strict 29-Fold LOGO)
| model_name | accuracy | balanced_accuracy | macro_f1 | bulk_recall | rt_recall | str_recall | elapsed_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sequence MLP (Flattened Slices) | 0.5181 | 0.5296 | 0.5042 | 0.3093 | 0.5405 | 0.7391 | 60.39 |
| 1D CNN (Temporal Convolutions) | 0.4838 | 0.4854 | 0.4677 | 0.2821 | 0.5264 | 0.6477 | 88.27 |
| Small GRU (Recurrent Transitions) | 0.4614 | 0.4808 | 0.4454 | 0.2421 | 0.4689 | 0.7313 | 104.8 |

## 3. Comparison Against Tabular Baselines (Phase 9 Champion & Trees)
| Model / Pipeline | Family | Accuracy | Balanced Acc | Macro F1 | Bulk Recall | Real-Time Recall | Streaming Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Phase 9 Optimal Tri-Ensemble** | Tabular Weighted Soft Voting | 64.87% | 69.26% | 0.6534 | 71.28% | 53.77% | 82.72% |
| **RBF SVM Champion (C=50, H=5)** | Tabular Kernel Machine | 63.75% | 68.70% | 0.6383 | 70.35% | 51.37% | 84.39% |
| **LightGBM Baseline** | Tabular GBDT | 58.94% | 60.49% | 0.5890 | 55.73% | 56.27% | 69.45% |
| **Sequence MLP (Flattened Slices)** | Neural Sequence | 51.81% | 52.96% | 0.5042 | 30.93% | **54.05%** | 73.91% |
| **1D CNN (Temporal Convolutions)** | Neural 1D Conv | 48.38% | 48.54% | 0.4677 | 28.21% | **52.64%** | 64.77% |
| **Small GRU (Recurrent Transitions)** | Neural Recurrent | 46.14% | 48.08% | 0.4454 | 24.21% | 46.89% | 73.13% |

## 4. Key Findings & Diagnostic Insights
1. **Real-Time Sensitivity Advantage:**
   - The Sequence MLP achieved **54.05% Real-Time Recall**, beating the Phase 9 Champion RBF SVM (51.37%) and approaching LightGBM (56.27%).
   - The 1D CNN also achieved **52.64% Real-Time Recall**, demonstrating that temporal pacing and packet size changes across the [1-5] -> [6-10] -> [11-15] -> [16-20] horizons provide strong inductive signals specifically for interactive/real-time streams.
2. **Bulk Data Degradation:**
   - Pure sequence models struggled on Bulk Data recall (24% - 31%) compared to tabular models (70%+). Bulk transfers have long idle periods and burst variations that dilute recurrent representations when constrained to only 20 packets without explicit aggregate statistical moments.
3. **Model Complexity & Generalization:**
   - Sequence MLP outperformed both 1D CNN and GRU. With only 4 temporal steps, recurrent gating (GRU) and convolution parameters suffer higher variance under 29-fold group shifts. The simpler Sequence MLP with dropout regularized better.
4. **Ensemble Utility:**
   - Out-of-fold predictions (`oof_pred_*.npy`) and probability distributions (`oof_prob_*.npy`) provide diverse, non-tree representations that can be leveraged as secondary features in meta-stacking and hybrid ensemble pipelines.
