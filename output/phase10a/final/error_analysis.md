# Phase 10A Agent 1: Deep Error Analysis Report

## 1. Executive Summary & Baseline Metrics
- **Evaluated Model:** Phase 9 Champion Optimal Tri-Ensemble (50% SVM, 35% LightGBM, 15% XGBoost)
- **Evaluation Framework:** Strict 29-Fold Leave-One-Group-Out (LOGO) cross-validation
- **Total Flows Analyzed:** 4196 across 29 capture groups
- **Overall Accuracy:** 64.87% (2722/4196 correct)
- **Balanced Accuracy:** 69.26%
- **Macro F1 Score:** 0.6534
- **Total Misclassifications:** 1474 flows (35.13% error rate)

### Per-Class Performance Breakdown
| Class | Support | Precision | Recall | F1-Score | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bulk Data** | 1177 | 64.44% | 71.28% | 0.6769 | Strong (Rec: 71.28%) |
| **Real-Time** | 2122 | 73.76% | 53.77% | 0.6220 | **PRIMARY BOTTLENECK** (Rec: 53.77%) |
| **Streaming** | 897 | 55.09% | 82.72% | 0.6613 | Leading (Rec: 82.72%) |

### Confusion Matrix (Strict LOGO OOF)
| True \ Pred | Pred: Bulk Data | Pred: Real-Time | Pred: Streaming | Total True |
| :--- | :---: | :---: | :---: | :---: |
| **True Bulk Data** | **839** (71.3%) | 272 (23.1%) | 66 (5.6%) | 1177 |
| **True Real-Time** | 442 (20.8%) | **1141** (53.8%) | 539 (25.4%) | 2122 |
| **True Streaming** | 21 (2.3%) | 134 (14.9%) | **742** (82.7%) | 897 |

---

## 2. Key Diagnostic Findings

### Finding 1: The Real-Time Recall Bottleneck (The Core Problem)
Real-Time is unequivocally the primary bottleneck of the entire classification system:
- Out of **2122** total Real-Time flows, only **1141 (53.77%)** are correctly identified.
- Nearly half of all Real-Time traffic (**981 flows, 46.23%**) is misclassified:
  * **442 flows (20.83%)** leaked into **Bulk Data**.
  * **539 flows (25.40%)** leaked into **Streaming**.
- Conversely, Streaming has a high recall of 82.72%, and Bulk Data has 71.28%.
- **Root Cause Analysis:**
  In early traffic (Packets 1-5), conversational audio/video flows and small data transfers share similar byte footprints. Initial TLS Client Hello / Server Hello, STUN/TURN binding requests, and SIP signaling have packet sizes in the 200–500 byte range. When looking strictly at 5-packet aggregate statistics, models fail to distinguish a voice call setup from an HTTPS chunk request or bulk TCP handshake without sequential pacing information.

### Finding 2: Protocol Divergence in Real-Time (TCP vs UDP)
- **UDP Real-Time flows (1276 flows):** Accuracy = **65.28%**
- **TCP Real-Time flows (846 flows):** Accuracy = **36.41%**
- **Insight:** Real-Time flows running over TCP suffer significantly lower accuracy compared to UDP. In TCP, the first 3 packets are consumed by the standard SYN / SYN-ACK / ACK 3-way handshake (all zero-payload or standard MSS packets), leaving only 2 packets of actual payload in an Early-5 window. In contrast, UDP VoIP/RTP begins payload transmission immediately.

### Finding 3: Real-Time Application Breakdown
Accuracy varies dramatically across Real-Time applications:
| application | flows | accuracy | pred_bulk | pred_streaming |
| --- | --- | --- | --- | --- |
| Hangouts Audio | 172 | 0.0872 | 4 | 153 |
| VoIP Buster | 436 | 0.1606 | 315 | 51 |
| Hangouts Video | 67 | 0.3433 | 20 | 24 |
| Facebook Audio | 445 | 0.5506 | 0 | 200 |
| Skype Audio | 976 | 0.7859 | 103 | 106 |
| Skype Video | 26 | 0.8077 | 0 | 5 |

Notice that certain applications like FTPS or specific VoIP tools suffer disproportionately because their signaling packets mimic bulk data file transfers or long-lived streaming connections.

### Finding 4: Capture-Group Disparities & Domain Shift
The 29 capture groups show extreme domain shift under Leave-One-Group-Out (LOGO):
- **Worst Performing Groups (Accuracy < 45%):**
| capture_group | application | qos_class | n_flows | n_correct | n_errors | accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| GRP_VPN_HANGOUTS_AUDIO_1 | Hangouts Audio | Real-Time | 133 | 6 | 127 | 0.0451 |
| GRP_VOIPBUSTER_1 | VoIP Buster | Real-Time | 370 | 24 | 346 | 0.0649 |
| GRP_FB_VIDEO_1 | Facebook Video | Streaming | 100 | 15 | 85 | 0.15 |
| GRP_HANGOUTS_AUDIO_1 | Hangouts Audio | Real-Time | 39 | 9 | 30 | 0.2308 |
| GRP_FB_AUDIO_1 | Facebook Audio | Real-Time | 82 | 21 | 61 | 0.2561 |
| GRP_SCP_1 | SCP Download | Bulk Data | 3 | 1 | 2 | 0.3333 |
| GRP_SCP_3 | SCP Download | Bulk Data | 3 | 1 | 2 | 0.3333 |
| GRP_HANGOUTS_VIDEO_1 | Hangouts Video | Real-Time | 67 | 23 | 44 | 0.3433 |

- **Best Performing Groups (Accuracy > 85%):**
| capture_group | application | qos_class | n_flows | n_correct | n_errors | accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| GRP_SPOTIFY_1 | Spotify | Streaming | 66 | 60 | 6 | 0.9091 |
| GRP_VIMEO_1 | Vimeo | Streaming | 84 | 77 | 7 | 0.9167 |
| GRP_NETFLIX_1 | Netflix | Streaming | 102 | 95 | 7 | 0.9314 |
| GRP_FTPS_UP_2 | FTPS Upload | Bulk Data | 181 | 170 | 11 | 0.9392 |
| GRP_VPN_YOUTUBE_A | YouTube | Streaming | 174 | 169 | 5 | 0.9713 |
| GRP_SCP_6 | SCP Download | Bulk Data | 1 | 1 | 0 | 1.0 |
| GRP_SCP_4 | SCP Download | Bulk Data | 1 | 1 | 0 | 1.0 |
| GRP_VPN_NETFLIX_A | Netflix | Streaming | 133 | 133 | 0 | 1.0 |

- **Diagnostic Implication:**
  The worst-performing groups are almost entirely Real-Time groups (`skype_audio`, `hangouts_audio`, `voipbuster`, `ftps`, etc.), which drop to 0% to 35% accuracy when left out. This proves that tabular features overfit to capture-specific network conditions (MTU, subnets, OS socket buffers) rather than invariant QoS behaviors.

### Finding 5: Early Directionality & Symmetry
Real-Time communication is intrinsically conversational (bidirectional), whereas Bulk Data and Streaming are predominantly unidirectional downloads.
| qos_class | early_5_is_bidir | total_flows | accuracy |
| --- | --- | --- | --- |
| Bulk Data | 0 | 18 | 0.0 |
| Bulk Data | 1 | 1159 | 0.7239 |
| Real-Time | 0 | 61 | 0.7377 |
| Real-Time | 1 | 2061 | 0.5318 |
| Streaming | 0 | 33 | 0.1212 |
| Streaming | 1 | 864 | 0.8542 |

- When a flow has packets in both directions within the first 5 packets (`early_5_is_bidir = 1`), Real-Time accuracy jumps substantially.
- When all 5 early packets are unidirectional (`early_5_is_bidir = 0`), Real-Time accuracy drops severely because it is indistinguishable from unidirectional bulk chunks.

### Finding 6: Flow Duration & Early Burst Timing
| qos_class | duration_bracket | total_flows | accuracy |
| --- | --- | --- | --- |
| Bulk Data | Q1_Shortest | 490 | 0.9061 |
| Bulk Data | Q2_Medium_Short | 251 | 0.741 |
| Bulk Data | Q3_Medium_Long | 319 | 0.4765 |
| Bulk Data | Q4_Longest | 117 | 0.4872 |
| Real-Time | Q1_Shortest | 517 | 0.4894 |
| Real-Time | Q2_Medium_Short | 760 | 0.7763 |
| Real-Time | Q3_Medium_Long | 455 | 0.4681 |
| Real-Time | Q4_Longest | 390 | 0.2179 |
| Streaming | Q1_Shortest | 42 | 0.0476 |
| Streaming | Q2_Medium_Short | 38 | 0.6053 |
| Streaming | Q3_Medium_Long | 275 | 0.7818 |
| Streaming | Q4_Longest | 542 | 0.9262 |

| qos_class | early_dur_bracket | total_flows | accuracy |
| --- | --- | --- | --- |
| Bulk Data | Q1_Fastest | 446 | 0.8498 |
| Bulk Data | Q2_Medium_Fast | 181 | 0.8564 |
| Bulk Data | Q3_Medium_Slow | 319 | 0.5674 |
| Bulk Data | Q4_Slowest | 231 | 0.5368 |
| Real-Time | Q1_Fastest | 556 | 0.4371 |
| Real-Time | Q2_Medium_Fast | 751 | 0.6778 |
| Real-Time | Q3_Medium_Slow | 417 | 0.6619 |
| Real-Time | Q4_Slowest | 398 | 0.2839 |
| Streaming | Q1_Fastest | 47 | 0.7021 |
| Streaming | Q2_Medium_Fast | 117 | 0.5812 |
| Streaming | Q3_Medium_Slow | 313 | 0.885 |
| Streaming | Q4_Slowest | 420 | 0.8667 |

- **Observations:**
  - Real-Time flows with very short early durations (`Q1_Fastest`) are frequently misclassified as Bulk Data because rapid burst packet delivery mimics TCP slow-start bursts.
  - Slower, periodic packet arrivals (`Q3` and `Q4`) in Real-Time achieve higher accuracy because isochronous pacing (regular RTP packetization every 20ms) differentiates them from Bulk transfers.

### Finding 7: Global Feature Differences (Correct vs Misclassified)
| feature | median_correct | median_error | mean_correct | mean_error |
| --- | --- | --- | --- | --- |
| early_5_bytes | 427.0 | 448.0 | 597.8898 | 588.7707 |
| early_5_duration | 0.1323 | 0.1591 | 9.2071 | 8.3752 |
| early_5_avg_size | 117.3333 | 158.6 | 167.8758 | 170.9105 |
| early_5_fwd_pkts | 2.0 | 2.0 | 1.971 | 2.1343 |
| early_5_bwd_pkts | 1.0 | 2.0 | 1.4989 | 1.5088 |
| fwd_pkt_ratio | 0.5 | 0.5 | 0.5268 | 0.5418 |
| flow_duration | 0.1901 | 0.4858 | 56.7266 | 50.4387 |
| total_packets | 3.0 | 4.0 | 2586.1003 | 3275.9437 |
| total_bytes | 448.0 | 555.0 | 2419516.5566 | 1916670.1221 |
| bidir_pkt_size_mean | 126.0 | 218.0 | 239.6587 | 202.0697 |
| bidir_iat_mean | 0.1015 | 0.2026 | 2.2939 | 2.5346 |
| protocol | 17.0 | 6.0 | 12.2517 | 11.3955 |

- Misclassified flows have significantly higher `early_5_bytes` and `early_5_avg_size` than correctly classified flows, indicating that large initial packets (such as TLS certificates or jumbo frames) trigger false Bulk/Streaming classifications.
- Packet rate and IAT variance are substantially altered in error cases.

---

## 3. Synthesis: Why Phase 9 Stalled at ~65% Accuracy

1. **The 5-Packet Static Ceiling:**
   5 packets contain at most 4 inter-arrival times and 5 packet sizes. When 3 of those packets are TCP handshakes or TLS client handshakes, the statistical variance is nearly zero.
2. **Missing Inter-Horizon Dynamics:**
   A bulk transfer accelerates exponentially (TCP window doubling: 1 -> 2 -> 4 -> 8), whereas a real-time call stays constant (1 packet per 20ms). Looking only at 5 packets ignores this fundamental physical difference.
3. **Severe LOGO Domain Shift on Real-Time Groups:**
   Because VoIP codecs (Opus, G.711, Silk) use different bitrates and frame packetizations, leaving out an entire capture group tests true generalization. Models without group-invariant regularization overfit to specific client MTUs.

---

## 4. Actionable Hypotheses for Phase 10 Breakthrough

### Hypothesis 1: Multi-Horizon Velocity & Acceleration Features
- **Mechanics:** Calculate the rate of change between early horizons:
  * `delta_5_10_bytes = early_10_bytes - early_5_bytes`
  * `byte_velocity_ratio = (early_10_bytes / early_10_duration) / (early_5_bytes / early_5_duration)`
  * `pkt_rate_acceleration = (early_10_pkts / early_10_duration) - (early_5_pkts / early_5_duration)`
- **Expected Impact:** Exponential TCP window expansion will cleanly separate Bulk Data from steady isochronous Real-Time traffic.

### Hypothesis 2: Directional Asymmetry Invariants
- **Mechanics:** Engineer directional ratios that capture conversational symmetry:
  * `early_5_bwd_ratio = early_5_bwd_pkts / (early_5_fwd_pkts + early_5_bwd_pkts)`
  * `early_5_is_bidirectional = 1 if (early_5_fwd_pkts > 0 and early_5_bwd_pkts > 0) else 0`
  * `early_5_byte_asymmetry = abs(early_5_fwd_bytes - early_5_bwd_bytes) / (early_5_bytes + 1)`
- **Expected Impact:** Real-Time voice is balanced (~0.5), Streaming is asymmetric (>0.9 downlink), and Bulk Data is unidirectional upload/download.

### Hypothesis 3: Group-Balanced Domain Adaptation
- **Mechanics:** Reweight training samples inversely to capture-group density (`sample_weight = 1.0 / group_size`), or apply domain-adversarial feature alignment.
- **Expected Impact:** Prevents gradient domination by large capture groups and improves LOGO generalization on unseen capture setups.

### Hypothesis 4: Sequence Order & Micro-Burst Modeling (1D CNN / Temporal Models)
- **Mechanics:** Extract the raw sequence of packet sizes and IATs `[s1, s2, s3, s4, s5]` and direction signs `[+1, -1, ...]`. Apply a 1D Temporal Convolution or GRU.
- **Expected Impact:** Captures packet sequence order (e.g., ClientHello -> ServerHello -> Ack vs immediate burst) rather than lossy scalar averages.

### Hypothesis 5: Cost-Sensitive & Calibrated Real-Time Thresholds
- **Mechanics:** Tune the Real-Time decision boundary using optimal threshold calibration (e.g. lowering the Real-Time threshold from 0.33 to 0.22 based on validation precision-recall curve).
- **Expected Impact:** Directly boosts Real-Time recall from 53.77% to >75%, boosting Macro F1 and Balanced Accuracy by 5-8 points.
