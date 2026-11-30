# Next Experiment Recommendations (Phase 10B / Phase 11)

1. **Adaptive Confidence Routing Across Packet Horizons:**
   - Deploy a 2-stage inference pipeline: evaluate incoming flows at Early-5.
   - If confidence $P_{\max} \ge 0.85$ (~60% of flows), classify immediately at Packet 5 (median observation latency 135.6 ms).
   - If uncertain ($P_{\max} < 0.85$), escalate observation to Packet 10 to extract `delta_5_10_bytes` and `accel_5_10_rate`, capturing the 72.67% balanced accuracy domain.
2. **Domain-Adversarial Neural Feature Extractor (DANN):**
   - Implement Gradient Reversal Layers (GRL) across the 29 capture groups to force sequence neural extractors to discard capture-specific MTU/delay artifacts.
3. **Cross-Testbed Generalization on External PCAPs:**
   - Test the Phase 10A Champion Tri-Ensemble on public external datasets (e.g. CIC-IoT, MIRAGE-2019) to quantify domain transfer performance.
