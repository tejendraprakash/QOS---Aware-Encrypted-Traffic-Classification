# Repository-Wide Cleanup Audit & Governance Specification

**Project Title:** QoS-Aware Encrypted Network Traffic Classification for Next-Generation Networks  
**Date:** November 30, 2026  
**Auditor:** Automated Repository Governance Engine  
**Status:** Audit Completed & Verified  

---

## 1. Executive Summary

This audit evaluates all files, directories, datasets, scripts, experiment artifacts, and documentation across the entire `EncryptedTrafficResearch` repository following the successful completion of Phase 10B. 

### Core Audit Principles:
1. **Zero Scientific Loss:** No empirical evidence, model weights, confusion matrices, out-of-fold predictions, or manuscript evidence will be removed.
2. **Reproducibility Preservation:** All original raw PCAPs (`data/raw/` and `Dataset/`), clean processed datasets (`output/phase6d/clean_track_b_flows.csv`), and execution scripts required to reproduce reported metrics are strictly preserved.
3. **Targeted Hygiene:** Only verified transient caches, unit-test temporary directories, and redundant duplicate binary arrays in documentation directories are marked for deletion.
4. **Active Workspace Safety:** Files currently open in the researcher's active editor session (`scripts/campaign_evaluation_engine.py`) and scripts referenced by active workflows are preserved in place.

---

## 2. Comprehensive Inventory & Categorization Table

| Path / Target | Category | Size / Files | Duplicated? | Script References | Git Tracked? | Risk Level | Proposed Action | Detailed Justification |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `data/raw/` | Dataset | 13.20 GB (37 files) | Mirrored from `Dataset/` | Yes (`flow_extractor.py`, `run_pipeline_end_to_end.py`, dashboard) | No (`.gitignore`) | **CRITICAL** | **KEEP** | Primary raw PCAP dataset containing the 37 capture sessions audited in Phase 1-4. Mandatory for raw packet extraction. |
| `Dataset/` | Dataset | 13.20 GB (37 files) | Exact source of `data/raw/` | No | No (`.gitignore`) | **CRITICAL** | **KEEP** | Pristine untouched source directory preserved since Phase 1 under strict data governance rules. |
| `ISCX dataset/` | Dataset | 25.82 GB (161 files) | No | Yes (Phase 4 audit notes) | No (`.gitignore`) | **CRITICAL** | **KEEP** | Complete UNB ISCX VPN-NonVPN 2016 benchmark dataset (140 PCAPs, 20 ARFFs) preserved for future external holdout generalization. |
| `output/phase6d/` | Dataset / Audit | 4.25 MB (13 files) | No | Yes (`phase9_engine.py`, `phase10_engine.py`, all phase 10 scripts) | Yes | **CRITICAL** | **KEEP** | Contains `clean_track_b_flows.csv` (4,196 flows) and `clean_track_b_folds.csv` (29-fold LOGO splits) with 0% noise and 0% leakage. |
| `output/phase10b/final/` | Results | 3.45 MB (17 files + OOFs) | No | Yes (Consolidation engine) | Yes | **CRITICAL** | **KEEP** | Final deliverables for Phase 10B including `phase10b_report.md`, `model_comparison.csv`, `nested_validation_results.csv`, `per_class_metrics.csv`, and champion configs. |
| `output/phase10b/agents/` | Results | Included above | No | Yes (Consolidation engine) | Yes | **HIGH** | **KEEP** | Individual agent outputs (Agent 1 nested gap, Agent 2 domain gen, Agent 3 causal features, Agent 4 ensemble opt, Agent 5 adaptive, Agent 6 domain models, Agent 7 audit). |
| `output/phase10a/final/` | Results | 9.16 MB (162 files) | No | Yes (Phase 10B baseline comparisons) | Yes | **HIGH** | **KEEP** | Phase 10A champion results, feature importance tables, and exploratory sequence model comparisons. |
| `output/phase9/` | Results | 11.73 MB (350 files) | No | Yes (Historical baseline) | Yes | **HIGH** | **KEEP** | Phase 9 multi-agent optimization campaign results across 87 machine learning models. |
| `output/phase7/` | Results | 0.84 MB (8 files) | No | Yes (`evaluate_phase7_results.py`, manuscript) | Yes | **CRITICAL** | **KEEP** | Closed-loop network emulation run metrics, aggregate scenario tables, per-class performance, and 3GPP SLA compliance audits. |
| `output/phase7_6_fast/`, `phase7_7/` | Results | 1.67 MB (19 files) | No | Yes (`run_pipeline_end_to_end.py`) | Yes | **HIGH** | **KEEP** | Phase 7.6 / 7.7 model optimization and causal feature verification models. |
| `output/phase4/`, `phase5/`, `phase6/`, `phase6b/`, `phase6c/`, `phase6d2/`, `phase6d3/` | Results / Audit | ~25 MB | No | Yes (Audit reports) | Yes | **MEDIUM** | **KEEP** | Historical phase audit trails establishing the scientific record of forensic noise elimination. |
| `output/model_improvement_campaign/`, `output/advanced_optimization_campaign/` | Results | 7.80 MB (339 files) | No | Yes (Intermediate campaign history) | Yes | **MEDIUM** | **KEEP** | Detailed intermediate campaign logs from Nov 25 prior to Phase 9 unification. |
| `output/runtime_verification/` (Core files) | Verification | ~1 MB | No | Yes (`run_pipeline_end_to_end.py`) | Yes | **HIGH** | **KEEP** | Runtime verification deliverables: `e2e_simulation_metrics.csv`, `inferred_flows.csv`, `RUNTIME_VERIFICATION_REPORT.md`, `early5_xgboost_model.json`. |
| `output/runtime_verification/temp_input_pcap/` | Temporary | 96 KB (1 file) | Yes (`scpDown4.pcap`) | No (Created by test) | No (`.gitignore`) | **LOW** | **SAFE DELETE** | Ephemeral directory created during test pipeline execution. |
| `output/runtime_verification/test_input/` | Temporary | 96 KB (1 file) | Yes (`scpDown4.pcap`) | No (Created by test) | No (`.gitignore`) | **LOW** | **SAFE DELETE** | Ephemeral directory created during unit test execution. |
| `output/runtime_verification/test_flows/` | Temporary | 20 KB (4 files) | Yes (Generated by test) | No (Created by test) | No (`.gitignore`) | **LOW** | **SAFE DELETE** | Ephemeral flow extraction output created during unit test execution. |
| `research_notes/` (Core notes & Manuscript) | Documentation | 1.02 MB (71 files) | No | Yes (All documentation) | Yes | **CRITICAL** | **KEEP** | All research notes across Phases 1-10B, including [`research_notes/phase8/MANUSCRIPT_DRAFT.md`](file:///c:/Users/saipr/OneDrive/Desktop/EncryptedTrafficResearch/research_notes/phase8/MANUSCRIPT_DRAFT.md). |
| `research_notes/phase10b/oof_predictions/` | Redundant Binary | 3.27 MB (53 files) | **YES** (100% duplicate of `output/phase10b/final/oof_predictions/`) | No (Docs only) | No (`.gitignore`) | **LOW** | **SAFE DELETE** | Duplicate binary arrays accidentally copied into the documentation tree. The authoritative copy is safely kept in `output/phase10b/final/oof_predictions/`. |
| `catboost_info/` | Cache / Logs | 0.03 MB (4 files) | No | No (CatBoost internal) | No (`.gitignore`) | **LOW** | **SAFE DELETE** | Transient CatBoost training logs and temporary cache files. Automatically regenerated if CatBoost is retrained. |
| `scripts/__pycache__/`, `dashboard/__pycache__/`, `tests/__pycache__/` | Cache | 0.50 MB | No | No (Python internal) | No (`.gitignore`) | **LOW** | **SAFE DELETE** | Python bytecode cache. Automatically regenerated on execution. |
| `scripts/` (Production & Active Phase Runners) | Code | 0.76 MB (59 files) | No | Yes (Active pipeline & user editor) | Yes | **CRITICAL** | **KEEP** | All active scripts including `flow_extractor.py`, `simulate_phase7_qos.py`, `run_pipeline_end_to_end.py`, `phase9_*.py`, `phase10a_*.py`, `phase10b_*.py`, and open editor files. |
| `dashboard/` | Application | 1.51 MB (22 files) | No | Yes (Streamlit UI) | Yes | **CRITICAL** | **KEEP** | Interactive 8-page Streamlit dashboard providing visual validation, analytics, and demonstration capabilities. |
| `tests/` | Tests | 0.02 MB (2 files) | No | Yes (`unittest`) | Yes | **CRITICAL** | **KEEP** | Formal test suite (`test_pipeline_runner.py`) verifying pipeline integrity, file locking, and error handling. |
| `archive/` | Archive | 0.32 MB (26 files) | No | No (Historical reference) | Yes | **MEDIUM** | **KEEP** | Legacy runners and audit scripts from earlier phases. |
| `.agents/` | Configuration | 0.04 MB (9 files) | No | Yes (Autonomous agents) | Yes | **HIGH** | **KEEP** | Specialized agent role definitions and prompt specifications. |
| `Research Paper.pdf` & `extracted_paper_text.txt` | Literature | 7.35 MB | No | Yes (Literature review) | Yes | **HIGH** | **KEEP** | Reference publication (Huang et al., 2021) and its extracted text used for forensic comparative benchmarking. |
| `README.md`, `RUN_PROJECT.md`, `audit_manifest.json`, `.gitignore` | Project Config | ~22 KB | No | Yes (Repository setup) | Yes | **CRITICAL** | **KEEP** | Core project entry points, operational documentation, and git configuration. |

---

## 3. Four-Tier Classification Summary

### Category A: Verified Safe Deletions (Zero Scientific Value, Transient Clutter)
1. `catboost_info/` (4 files, temporary training logs and scratch files)
2. `dashboard/__pycache__/`, `scripts/__pycache__/`, `tests/__pycache__/` (compiled bytecode caches)
3. `output/runtime_verification/temp_input_pcap/` (transient test PCAP copy)
4. `output/runtime_verification/test_input/` (transient test PCAP copy)
5. `output/runtime_verification/test_flows/` (transient unit test extraction output)
6. `research_notes/phase10b/oof_predictions/` (53 duplicate `.npy` binary arrays; authoritative originals preserved in `output/phase10b/final/oof_predictions/`)

### Category B: Archive Instead of Deletion
- All previous historical audit and legacy runners are already systematically organized within `archive/legacy_phase_runners/` and `archive/audits/`.
- No additional scripts will be forcibly moved at this time to protect active user editor sessions and preserve import path stability.

### Category C: Strictly Preserved (Authoritative Research Assets)
- All raw datasets (`data/raw/`, `Dataset/`, `ISCX dataset/`)
- Clean Track B dataset (`output/phase6d/clean_track_b_flows.csv`)
- Phase 7 QoS simulation engine and verified metrics (`output/phase7/`, `scripts/simulate_phase7_qos.py`)
- Phase 9 87-model campaign benchmark results (`output/phase9/`)
- Phase 10A exploratory and sequence model deliverables (`output/phase10a/`)
- Phase 10B nested generalization results and champion configurations (`output/phase10b/final/`)
- Academic manuscript draft (`research_notes/phase8/MANUSCRIPT_DRAFT.md`)
- Interactive Streamlit dashboard (`dashboard/`)
- Unit and integration test suite (`tests/`)

### Category D: Needs Further Investigation
- None. All repository artifacts have been identified, verified against script references, and categorized.
