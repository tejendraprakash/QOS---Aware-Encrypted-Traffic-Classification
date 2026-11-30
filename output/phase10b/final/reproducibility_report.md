# Phase 10B Reproducibility Report

## 1. Experimental Integrity
- **Dataset:** `output/phase6d/clean_track_b_flows.csv` (4,196 flows, 29 groups).
- **Validation Scheme:** Strict 29-Fold Leave-One-Group-Out (LOGO) cross-validation.
- **Nested Protocol:** All ensemble weights, confidence cascading thresholds, and feature scalers are selected strictly within inner training partitions.
- **Deterministic Settings:** Random seed 42 enforced across all tree splitters, SVM optimizers, and CV generators.

## 2. Command to Reproduce Deliverables
```bash
python scripts/phase10b_coordinator_consolidation.py
```
