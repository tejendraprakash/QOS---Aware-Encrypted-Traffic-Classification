# Phase 10A Reproducibility Report

## 1. Experimental Specifications
- **Clean Dataset:** `output/phase6d/clean_track_b_flows.csv`
- **Total Flows:** 4,196 flows
- **Capture Groups:** 29 physical capture groups (disjoint under LOGO)
- **Class Breakdown:** Bulk Data (1,177 flows, 28.05%), Real-Time (2,122 flows, 50.57%), Streaming (897 flows, 21.38%)
- **Validation Scheme:** Strict 29-Fold Leave-One-Group-Out (LOGO) cross-validation.
- **Random Seed:** 42 across all probabilistic models and data splitters.

## 2. Environment & Software Stack
- Python 3.13 / Windows Subsystem
- Scikit-Learn 1.6+, LightGBM 4.5+, XGBoost 2.1+, CatBoost 1.2+, PyTorch 2.6+
- Deterministic single-threaded execution (`n_jobs=1`, `thread_count=1`, `LOKY_MAX_CPU_COUNT=4`).

## 3. Reproduction Command
To reproduce all Phase 10A deliverables and nested cross-validation:
```bash
python scripts/phase10a_finalize_deliverables.py
```
