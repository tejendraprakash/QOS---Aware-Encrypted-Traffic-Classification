# Early Horizon Tradeoff Analysis: Early-5 to Early-20

## 1. Classification Performance vs. Observation Latency

| Horizon | Observed Packets | Median Flow Duration | P95 Flow Duration | SVM Accuracy | SVM Balanced Acc | SVM Macro F1 | SVM Real-Time Recall |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Early-5** | 5 pkts | 135.64 ms | 90111.96 ms | **63.75%** | 68.70% | **0.6383** | 51.37% |
| **Early-10** | 10 pkts | 161.74 ms | 128359.27 ms | **64.18%** | 67.10% | **0.6378** | 55.18% |
| **Early-15** | 15 pkts | 169.2 ms | 149745.29 ms | **58.10%** | 61.39% | **0.5780** | 48.68% |
| **Early-20** | 20 pkts | 186.51 ms | 149901.96 ms | **60.39%** | 64.79% | **0.6046** | 47.22% |

---

## 2. Key Scientific Findings on Decision Horizons

1. **Information Gain Beyond Handshakes:**
   - In Early-5, connections are dominated by initial cryptographic handshakes.
   - At Early-10, Early-15, and Early-20, post-handshake payload dynamics (e.g. continuous isochronous VoIP frames vs bursty video segment buffers) begin to manifest.
2. **QoS Enforcement Latency Tradeoff:**
   - Early-5 makes decisions within median **135.64 ms**, enabling immediate line-rate hardware queue mapping before buffers fill.
   - Early-20 delays queue assignment until median **186.51 ms**, which risks initial packet queue misplacement for high-priority Real-Time flows.
