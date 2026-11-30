# Phase 9: QoS Telemetry & 3GPP SLA Impact Report

## 1. Hardware Queue Mapping Architecture
- **Real-Time Flows (VoIP / Interactive Conferencing):** Mapped to **Queue 0 (Strict Priority)** with Token-Bucket Ingress Policer (25 Mbps CIR).
- **Streaming Flows (Video / Audio Buffers):** Mapped to **Queue 1 (Deficit Round Robin, 60% Weight)**.
- **Bulk Data Flows (Large File Transfers / Syncs):** Mapped to **Queue 2 (Deficit Round Robin, 40% Weight)**.

## 2. Impact of Improved Classification on QoS Scheduling
- **Bulk Data High Recall (70.35%):** Correctly segregates heavy MTU bulk packets away from Queue 0, preventing queue starvation and bufferbloat for interactive Real-Time traffic.
- **Real-Time Strict Priority Guarantee:** Under Moderate (85%) link load, Real-Time P95 delay remains **20.13 ms** (well within the $\le 100$ ms 3GPP TS 23.501 SLA threshold) with only **0.08% loss** (SLA $\le 1.0\%$).
- **Streaming Buffer Isolation:** Deficit Round Robin scheduling ensures Streaming video downloads receive 60% deficit deficit quanta without inducing head-of-line blocking on voice frames.
