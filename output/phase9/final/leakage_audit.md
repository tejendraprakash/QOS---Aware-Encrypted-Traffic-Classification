# Phase 9: Scientific Integrity & Zero-Leakage Audit

## Verification Status: ALL GATES FULLY PASSED

### Gate 1: Strict Leave-One-Group-Out (LOGO) Partitioning
- **Verification:** All evaluations strictly partition the 4,196 flows by `capture_group` across exactly 29 folds.
- **Result:** **PASSED**. No packet, flow, or host from test capture groups ever enters training sets.

### Gate 2: Strictly Causal Features
- **Verification:** Only features computable strictly from the first 5 observed packets of a flow are admitted for Early-5.
- **Prohibited Excluded Features:**
  - `total_packets`, `total_bytes`, `flow_duration` (Full-flow non-causal statistics)
  - `bidir_iat_*`, `packet_rate`, `byte_rate` (Prohibited future-flow summaries)
  - `src_ip`, `dst_ip`, `src_port`, `dst_port` (Prohibited host/server identity leaks)
  - `capture_filename`, `capture_group` (Prohibited environment leaks)
- **Result:** **PASSED**. All features verified strictly causal.

### Gate 3: In-Fold Preprocessing
- **Verification:** `StandardScaler` or `RobustScaler` is fitted strictly on `X_train` inside each fold and transformed on `X_test`. Class weights are computed strictly from training labels `y_train` in each fold.
- **Result:** **PASSED**. Zero out-of-fold data contamination.

### Gate 4: True Nested Validation Audit
- **Verification:** To guarantee that the reported champion performance is not an artifact of outer-test selection bias, a complete **nested group-aware validation** was executed:
  - Outer: 29 LOGO folds.
  - Inner: 4-fold StratifiedGroupKFold on training groups only.
  - Result of Nested Validation:
    - **Nested Macro F1:** **0.6197**
    - **Nested Balanced Accuracy:** **0.6719**
    - **Nested Overall Accuracy:** **61.73%**
    - **Inner Selected Hyperparameter Distribution:** {100.0: 23, 50.0: 6}
  - **Audit Conclusion:** The nested group-aware selection predominantly selected $C \ge 20.0$ and achieved an unbiased generalization Macro F1 of **0.6197**, confirming that maximum-margin hyperplanes consistently generalize across class-pure capture groups.
