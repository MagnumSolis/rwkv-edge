# 19. Literature Map (abstract-level evidence only)

**Branch:** `lakshit/literature-map` · **Date:** 2026-10-24 · **Data:** [`data/literature_map.csv`](../data/literature_map.csv) (270 papers), raw metadata [`data/arxiv_raw.jsonl.gz`](../data/arxiv_raw.jsonl.gz)

> **Read this first.** Every claim below comes from arXiv **titles and abstracts only**. No full PDF was read. A field says "not stated" when the abstract does not say it, which is *not* the same as "the paper does not do it". Numbers are what abstracts report, not re-measured. Absence of a paper from this map is weak evidence that it does not exist: it only means my 45 queries did not surface it among their top results. Treat "open niche" statements as hypotheses to check against full texts.

## 1. How the map was built

- 45 arXiv API queries (A-H, appendix), 2019-01-01 to 2026-10-24, up to 100 results each, sorted by relevance, ≤1 request per 3 s. Groups A-D and H were restricted to cs.CV, cs.LG, eess.IV, cs.CR, cs.MM.
- Pool: 2,601 unique arXiv IDs → 2,596 after near-identical-title merge (5 merges) → 287 candidates ranked with per-group quotas → each abstract read by hand (regex hints for datasets/metrics were corrected) → 40 dropped as off-topic (generation-only, watermarking-only, medical/remote-sensing Mamba, etc.) → 23 backfills from the pool for under-covered groups. **Final: 270 papers**, all unique IDs.
- Topic counts: AI-generated video detection 48 · face deepfake detection 45 · temporal/motion/physics 35 · quantization/on-device 35 · rPPG/bio-signal 33 · RWKV/SSM/linear attention 33 · AI-generated image detection 26 · flow-matching/AR 15. (Group G only had 15 relevant papers after dropping unrelated flow-matching uses; the ≥20 quota could not be met honestly, so I kept all that were relevant.)
- Years: 2019: 1 · 2020: 4 · 2021: 11 · 2022: 10 · 2023: 17 · 2024: 54 · 2025: 80 · 2026: 93. The map is heavily recent: 2026 papers are the largest share.
- Relevance score to us: 3 = 57 papers, 2 = 108, 1 = 105. Rubric: 3 = directly informs temporal/physics/rPPG detection, RWKV/SSM forensics, or quantized edge deployment of such models; 2 = adjacent or a baseline/benchmark; 1 = background.
- Cross-dataset reported: yes 105 · no 103 · unclear 62. "yes" means the abstract mentions cross-dataset, cross-generator, unseen-generator or out-of-domain evaluation; it does not mean the protocol is rigorous (see the VidAudit finding below).
- Citation counts (*) come from Semantic Scholar on the day of the run (batch API, retried after 429s). 2026 papers show 0-4 simply because they are new.

## 2. Overview by topic

**A. AI-generated / text-to-video detection (48).** Fast-growing since Sora (2024). Benchmarks: GenVideo/DeMamba, GenVidBench, AIGVDBench, VidProM, EvalCrafter/VideoPhy, Chameleon, AEGIS, GenWorld, RA-Bench, RobustSora. Method families: (i) frozen foundation features + small head (VID-AID, ReStraV, EA-Swin), (ii) temporal-statistics / training-free (D3, SPLIT, ATSS, MTOR, CMTA, NSG-VD), (iii) optical-flow + RGB (AIGVDet, DuB3D), (iv) MLLM explainers (BusterX, Skyra, DAVID-XR1, Verus-Insight), (v) frequency/noise (SpecSem-Net, Noise Amplification). A visible trend in 2025-26: several independent groups report that fake videos have *unnaturally smooth or stable* feature/semantic trajectories (ReStraV, MAST, ATSS, MTOR, CMTA, SPLIT). Evaluation warning: VidAudit shows trivial confounds (clip length) can give LOGO AUC 0.998, and RobustSora shows detectors can rely on watermarks.

**B. Face-swap / reenactment deepfake detection (45).** The mature area. Standard cross-dataset protocol: train FaceForensics++, test Celeb-DF, DFDC, DFD, WildDeepfake (and DF40). Typical numbers from abstracts: FF++→Celeb-DF AUC 85-91% (WAVIE 0.852, TALL-Swin 90.79%, PhaseForensics 91.2%), FF++→DFDC about 81% AUC (CAST); a hybrid forensic model reports F1 0.77 on DFDC. Benchmarks/reality checks: DeepfakeBench, Celeb-DF++ (22 methods), Deepfake-Eval-2024 (AUC drops ~50% on in-the-wild video), a position paper arguing the face-swap threat model is out of date (2605.12075). Frozen CLIP/foundation + adapter is a common recipe (DeepFake-Adapter, WAVIE, CLIP PEFT).

**C. Temporal consistency, motion, physics (35).** Older line: motion/optical-flow/phase/landmark-trajectory (PhaseForensics, Co-Motion, STIL, 3D trajectories, kinematic inconsistencies). 2025-26 line: *explicitly physical* detectors (NSG-VD probability-flow, MotionPhys flow-trajectory geometry, HAAD Hamiltonian stability, distance-speech physics, GenWorld multi-view consistency, L3DE 3D coherence). Efficiency-oriented members: H.264 motion vectors, LADDER (CPU 7.2x real time), TALL.

**D. rPPG and biological signals (33).** Detector papers are few (≈12): FakeTransformer, DeepFakesON-Phys, PPG+AR, a heart-rate+landmark XGBoost, UMCL, Aletheia, DF-MoE, and three 2026 talking-face/behaviour papers. The rest are rPPG *estimators* (RhythmFormer, MMRPhys, LQ-rPPG, TYrPPG…), which matter for the estimator choice. Key cautions from abstracts: rPPG-only detection is generator-dependent and weak on talking-face fakes (AUC 0.806; per-generator 0.690-0.985); an older rPPG detector falls from AUC 0.999 to 0.622; rPPG networks can output a pulse where none exists; and a pulse can be synthesized into rendered avatars (Heartian).

**E. RWKV, linear attention, state-space vision (33).** Mamba dominates (Vim, Mamba-in-Mamba, many scan-order and applied variants). RWKV vision papers in the map: Bi-RWKV/mixed RWKV for image compression (LALIC, MRT), RWKV-SAM, RWKV-CLIP, ChangeRWKV, SCRWKV, EfficientIML, MG-RWKV, RWKVTTS, HFRWKV (FPGA). Forensics with SSM/RWKV is thin: DeMamba (video), WMamba (faces), a Vision-Mamba AIGI evaluation, MG-RWKV (localization), EfficientIML (image manipulation localization). Theory: Mamba ≈ linear attention with a forget gate (MILA), selective SSM expressivity.

**F. Quantization and on-device NPU deployment (35).** Large ViT PTQ literature (4-8 bit), activation-outlier work (QuantTune, NoisyQuant, a W8A8-collapse reproduction on BERT), and the small but directly relevant set on recurrent models: Quamba, MambaQuant, RWKVQuant, FEMBA (QAT needed), HFRWKV (hardware). NPU-specific vision/generative papers exist (EdgeDiT for Hexagon/ANE, MobileWan from Qualcomm, QUAD multi-LoRA on NPUs, MobileQuant arguing INT8 activations suit NPUs). Only **one** deepfake-specific quantization paper (DeFakeQ), and only **one** detector with a stated CPU speed (LADDER).

**G. Flow matching / FlowAR / HOFAR (15).** FlowAR and HOFAR are *generation* papers (HOFAR: theory plus modest empirical gains, no numbers in abstract). Around them: speed-ups (DiSA, StepVAR), theory (FlowAR circuit complexity), and unrelated flow-matching uses. The only forensic neighbours are detection of autoregressive-generated images (D³QE, group H) and training-data detection for AR models (ICAS). No paper in this map detects FlowAR/HOFAR-generated video.

**H. AI-generated image detection (26).** CLIP + adapter/PEFT (FatFormer, NS-Net, SemAnti, MoLD), frequency (FIRE, F²C, frequency masking), reconstruction-error (DEUA, GRRE, FIND, HFI), and attacks (StealthDiffusion). Useful transferable lessons: earlier ViT layers generalize better than the last layer (MoLD); removing CLIP semantics helps (NS-Net, SemAnti); FIND is reconstruction-free and 126x faster than reconstruction methods; frequency-masking training survives structured pruning.

## 3. Top 30 must-reads

| # | arXiv | Year | Cites* | Why it matters to us |
|---|---|---|---|---|
| 1 | [2507.00583](https://arxiv.org/abs/2507.00583) AI-Generated Video Detection via Perceptual Straightening | 2025 | 47 | ReStraV: curvature/step distance of DINOv2 feature trajectories, 98.63% AUROC on VidProM. Closest prior art to our feature-trajectory idea; we must differentiate. |
| 2 | [2508.00701](https://arxiv.org/abs/2508.00701) D3: Training-Free AI-Generated Video Detection Using Second-Order Feat | 2025 | 48 | D3: training-free second-order temporal differences (Newtonian motivation); +10.39% mAP on GenVideo; code available. |
| 3 | [2510.08073](https://arxiv.org/abs/2510.08073) Physics-Driven Spatiotemporal Modeling for AI-Generated Video Detectio | 2025 | 33 | NSG-VD: explicitly physics-driven (probability-flow conservation) video detector; the paper reviewers will compare our 'physics' claim to. |
| 4 | [2604.04029](https://arxiv.org/abs/2604.04029) ATSS: Detecting AI-Generated Videos via Anomalous Temporal Self-Simila | 2026 | 1 | ATSS: anomalous temporal self-similarity, 'AI videos follow deterministic anchor-driven trajectories'; same observation as ours, on four benchmarks. |
| 5 | [2607.02886](https://arxiv.org/abs/2607.02886) SPLIT: Training-Free AI-Generated and Partially Edited Video Detection | 2026 | 2 | SPLIT: training-free patch-token temporal roughness on a frozen encoder, evaluated at 0.1% FPR; nearly our pipeline minus RWKV and the edge angle. |
| 6 | [2608.20770](https://arxiv.org/abs/2608.20770) MotionPhys: Detecting AI-Generated Videos via Physical Consistency of  | 2026 | 0 | MotionPhys: optical-flow trajectory geometry as physical evidence, lightweight and interpretable; direct competitor to the physics pillar. |
| 7 | [2605.04405](https://arxiv.org/abs/2605.04405) Detecting Deepfakes via Hamiltonian Dynamics | 2026 | 0 | HAAD: Hamiltonian action / energy dissipation on a latent manifold; a physics-inspired trajectory statistic (images, cross-dataset). |
| 8 | [2405.19707](https://arxiv.org/abs/2405.19707) DeMamba: AI-Generated Video Detection on Million-Scale GenVideo Benchm | 2024 | 105 | DeMamba + GenVideo: the one state-space (Mamba) video detector and a million-video benchmark with cross-generator and degraded-video tasks. |
| 9 | [2501.11340](https://arxiv.org/abs/2501.11340) GenVidBench: A 6-Million Benchmark for AI-Generated Video Detection | 2025 | 27 | GenVidBench: cross-source, cross-generator splits; many 2025-26 detectors report on it. |
| 10 | [2601.11035](https://arxiv.org/abs/2601.11035) Your One-Stop Solution for AI-Generated Video Detection | 2026 | 15 | AIGVDBench: 31 generators, 440,000+ videos, 33 detectors, 1,500+ evaluations; best source of baselines. |
| 11 | [2606.31004](https://arxiv.org/abs/2606.31004) Auditing Generalization in AI-Generated Video Detection: A Six-Control | 2026 | 1 | VidAudit: a 3-feature clip-length classifier gets LOGO AUC 0.998 on GenVidBench until audited (0.529). Tells us how to evaluate honestly. |
| 12 | [2604.16486](https://arxiv.org/abs/2604.16486) Aletheia: Physics-Conditioned Localized Artifact Attention (PhyLAA-X)  | 2026 | 0 | Aletheia: optical-flow curl + specular + rPPG physics in one ensemble (FF++/Celeb-DF/DFDC). Nearest published match to our physics+rPPG ensemble, but built on heavy backbones. |
| 13 | [2604.16808](https://arxiv.org/abs/2604.16808) LADDER: Landmark-Only Lip-Sync Deepfake Detection Across Generators an | 2026 | 0 | LADDER: 0.31M-parameter landmark-trajectory detector, 7.2x real time on one CPU core, cross-generator and cross-language AUC. The only detector in the map with a stated CPU speed. |
| 14 | [2311.10788](https://arxiv.org/abs/2311.10788) Efficient Temporally-Aware DeepFake Detection using H.264 Motion Vecto | 2023 | 6 | H.264 motion vectors for deepfakes: free temporal cues from the codec, minimal compute, aimed at video calls. |
| 15 | [2607.21776](https://arxiv.org/abs/2607.21776) Physiological Signals as a Forensic Modality for Talking-Face Deepfake | 2026 | 0 | rPPG alone on talking-face fakes: AUC 0.806 and EER 27.8% on Celeb-DF++; DeepFakesON-Phys drops 0.999 -> 0.622. Sets realistic expectations for the rPPG branch. |
| 16 | [2609.22284](https://arxiv.org/abs/2609.22284) Complementary rPPG-Derived and Lip-Region Frequency Cues for Talking-F | 2026 | 0 | rPPG + lip-region DCT: concat fusion AUC 0.891 vs ~0.82 unimodal, but leave-one-generator-out average 0.798 and IP-LAP near chance. Honest ensemble numbers. |
| 17 | [2609.12668](https://arxiv.org/abs/2609.12668) Beyond Ambiguous Visual Cues: Studying Physiological Disruptions and C | 2026 | 0 | rPPG + facial behaviour co-attention, built on real rPPG datasets (COHFACE, UBFC-rPPG); 86.08% AUC on Celeb-DF-v2 transfer. |
| 18 | [2303.06452](https://arxiv.org/abs/2303.06452) Hallucinated Heartbeats: Anomaly-Aware Remote Pulse Estimation | 2023 | 3 | Hallucinated Heartbeats: rPPG nets output a pulse on videos with no live person. A failure mode our rPPG branch must guard against. |
| 19 | [2511.18983](https://arxiv.org/abs/2511.18983) UMCL: Unimodal-generated Multimodal Contrastive Learning for Cross-com | 2025 | 4 | UMCL: rPPG + landmark dynamics + semantic embeddings, aimed at cross-compression-rate robustness; very close to our ensemble. |
| 20 | [2010.00400](https://arxiv.org/abs/2010.00400) DeepFakesON-Phys: DeepFakes Detection based on Heart Rate Estimation | 2020 | 108 | DeepFakesON-Phys: the canonical rPPG deepfake detector (>98% AUC on Celeb-DF/DFDC) that later work shows does not transfer. |
| 21 | [2507.18015](https://arxiv.org/abs/2507.18015) Celeb-DF++: A Large-scale Challenging Video DeepFake Benchmark for Gen | 2025 | 34 | Celeb-DF++: 22 forgery methods (swap, reenactment, talking-face), 24 detectors; the current generalization test for face fakes. |
| 22 | [2307.01426](https://arxiv.org/abs/2307.01426) DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection | 2023 | 320 | DeepfakeBench: unified benchmark (15 detectors, 9 datasets); the codebase and protocols to reuse. |
| 23 | [2503.02857](https://arxiv.org/abs/2503.02857) Deepfake-Eval-2024: A Multi-Modal In-the-Wild Benchmark of Deepfakes C | 2025 | 101 | Deepfake-Eval-2024: in-the-wild 2024 fakes; open-source detectors lose ~50% AUC on video. The reality check for any cross-dataset claim. |
| 24 | [2604.08847](https://arxiv.org/abs/2604.08847) DeFakeQ: Enabling Real-Time Deepfake Detection on Edge Devices via Ada | 2026 | 2 | DeFakeQ: quantization tailored to deepfake detectors, mobile real-time deployment. Direct prior art for 'quantized on-device detector'. |
| 25 | [2607.00902](https://arxiv.org/abs/2607.00902) MG-RWKV: Multi-Grained Context-Aware RWKV for Temporal Forgery Localiz | 2026 | 1 | MG-RWKV: bidirectional RWKV for temporal forgery localization (Lav-DF); one of only two RWKV forensics papers in the map. |
| 26 | [2509.08583](https://arxiv.org/abs/2509.08583) EfficientIML: Efficient High-Resolution Image Manipulation Localizatio | 2025 | 0 | EfficientIML: EfficientRWKV backbone for diffusion-image manipulation localization, faster than ViT baselines; the other RWKV forensics paper. |
| 27 | [2505.03803](https://arxiv.org/abs/2505.03803) RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scal | 2025 | 4 | RWKVQuant: standard PTQ degrades badly on RWKV (non-linear operators, element-wise multiplies); ~3-bit with <1% loss on RWKV-6-14B. Language model, not vision. |
| 28 | [2410.13229](https://arxiv.org/abs/2410.13229) Quamba: A Post-Training Quantization Recipe for Selective State Space  | 2024 | 44 | Quamba: static INT8 for selective SSMs, 1.72x lower latency on Orin Nano with 0.9% accuracy drop; closest recipe for a linear recurrence on edge hardware. |
| 29 | [2501.13484](https://arxiv.org/abs/2501.13484) MambaQuant: Quantizing the Mamba Family with Variance Aligned Rotation | 2025 | 48 | MambaQuant: Quarot loses 21% on Vim-T even at W8A8; outliers amplified by the parallel scan. Same risk class as our W8A8 collapse. |
| 30 | [2603.26716](https://arxiv.org/abs/2603.26716) FEMBA on the Edge: Physiologically-Aware Pre-Training, Quantization, a | 2026 | 2 | FEMBA: Mamba EEG model; standard PTQ loses ~30% accuracy, QAT recovers it; runs on a microcontroller. Evidence that recurrent models need QAT. |

*Cites = Semantic Scholar count on the run date. Reasons are paraphrased from abstracts only.

## 4. Where our approach looks crowded vs open

Our approach = (1) on-device (quantized, NPU) Vision-RWKV, (2) feature-trajectory physics, (3) rPPG ensemble. Judgement from abstracts; verify against full texts before claiming novelty.

| Pillar | Status | Evidence in the map | What looks open |
|---|---|---|---|
| **Feature-trajectory physics on a frozen backbone** | **Crowded and moving fast (2025-26).** | ReStraV (DINOv2 curvature), D3 (second-order), NSG-VD (probability-flow), ATSS and CMTA and MTOR (semantic-trajectory regularity), SPLIT (patch-token temporal roughness at 0.1% FPR), MotionPhys (flow-trajectory geometry), HAAD (Hamiltonian stability), MAST (compact trajectories). At least six independent groups (ATSS, CMTA and MTOR share a GitHub owner, so likely one group), several training-free. | Using an RWKV recurrent *state* (not a frozen ViT/DINO) as the trajectory carrier; physics cues designed for fixed-point NPU arithmetic; strict-low-FPR, audited protocol (VidAudit) applied to these; showing the trajectory cue survives INT8. None of the abstracts mentions quantization of the trajectory feature. |
| **Vision-RWKV (or any RWKV) as the detector backbone** | **Open.** | RWKV in forensics only as MG-RWKV (temporal localization, audio-visual) and EfficientIML (image manipulation localization). Mamba has DeMamba, WMamba and a Vision-Mamba AIGI evaluation. No abstract reports an RWKV *real/fake video classifier*. | RWKV for AI-generated-video or deepfake classification with cross-generator evaluation. |
| **Quantized / NPU deployment of the detector** | **Mostly open, with one direct neighbour.** | DeFakeQ (quantization for deepfake detectors on mobile, no numbers in abstract); LADDER (CPU 7.2x real time); TALL, motion-vector detectors (efficiency claims, no device latency). SSM quantization is documented to be hard (MambaQuant: 21% loss at W8A8; Quamba needs special handling; FEMBA PTQ loses ~30%; RWKVQuant: standard PTQ degrades on RWKV). | Measured latency of a *video* detector on a phone NPU/Hexagon; per-layer W8A16 recipes for RWKV-style recurrences; DeFakeQ-style claims for RWKV/SSM models. |
| **rPPG as part of an ensemble** | **Moderately crowded for faces, open for generic AI video.** | rPPG+X ensembles exist: UMCL, Aletheia, DF-MoE, 2501.11927, 2609.12668, 2609.22284. Honest results show rPPG alone is weak on talking-face fakes and unstable per generator; rPPG nets can hallucinate pulses; pulses can be synthesized. | rPPG offers nothing for faceless AI video (the dominant AIGV benchmarks: GenVideo, GenVidBench). An ensemble that gates the rPPG branch on face presence and reports leave-one-generator-out numbers is not seen in the abstracts. No rPPG paper reports on-device cost (except MMRPhys' browser demo and LQ-rPPG's MACs). |
| **Flow matching / FlowAR / HOFAR** | **Generation side crowded; detection side empty.** | FlowAR, HOFAR, DiSA, StepVAR, NextStep-1, VideoAR. D³QE detects AR-generated *images*. | Detection of flow-AR-generated video; our "HOFAR head" stretch goal has no forensic precedent in the map (and HOFAR's own evidence is theoretical). |

**Cross-cutting points**
1. The 2026 literature is converging on the claim "fake videos are too smooth / too regular in time". Our differentiator cannot be that observation; it has to be *how cheaply and robustly* it is computed (RWKV state, INT8/W8A16, strict-FPR evaluation).
2. Honest evaluation is a gap we can fill: VidAudit shows confounds, and Deepfake-Eval-2024 shows large drops in the wild. Reporting leave-one-generator-out and operating-point recall would stand out.
3. rPPG should be sold as a face-only complement with explicit failure modes, not as a general cue.
4. Almost no detection paper reports measured on-device latency. A phone-NPU number would itself be a contribution.

## 5. Verification pass (20 random rows)

- Sample: `random.seed(20261024)`, 20 of 270 rows. For each I re-read the abstract and checked every filled field (task, method, datasets, metrics, cross-dataset flag, on-device field, code field).
- **Errors found: 1 of 20.** Row 2502.00594 (FastVim) said "GPU inference speedup"; the abstract says "inference speed" and never names a GPU. Corrected to "hardware not stated". Threshold for redoing the extraction was >2/20, so no redo.
- Limits of this check: the same reader did both extraction and verification (not independent), 20 rows is a small sample (a 1/20 rate is compatible with a true rate anywhere from about 0% to 25%), and I did not audit `topic`, `relevance_to_us` or `one_line_reason`, which are judgements. Soft spots I know of: `cross_dataset_reported = yes` is generous when an abstract only claims "generalization"; a handful of abstracts in the source data are truncated (HFI 2412.20704 is noted as such); a few rows carry small inferences in `on_device_or_latency_reported` such as "lightweight classifier", which are the authors' own wording.
- An automated overlap check (row task/method/dataset words vs the abstract) over all 270 rows found no ID/title mismatches (lowest word overlap 0.5, on plain-language task phrases).

## Appendix A. Query dry run (totalResults, `max_results=1`)

All 45 queries returned between 8 and 1,271 results (none 0, none above 20,000), so no query syntax needed fixing. Q19 (8 hits) was narrow, so Q45 (a broader rPPG-fake query) was added. The category filter was applied to groups A-D and H only. Full per-query log: [`data/arxiv_query_log.json`](../data/arxiv_query_log.json); queries: [`scripts/lit_queries.py`](../scripts/lit_queries.py).

| Q | Group | totalResults | fetched |
|---|---|---|---|
| 1 | A | 68 | 68 |
| 2 | A | 93 | 93 |
| 3 | A | 51 | 51 |
| 4 | A | 40 | 40 |
| 5 | A | 9 | 9 |
| 6 | A | 19 | 19 |
| 7 | B | 74 | 74 |
| 8 | B | 35 | 35 |
| 9 | B | 118 | 100 |
| 10 | B | 25 | 25 |
| 11 | B | 380 | 100 |
| 12 | B | 21 | 21 |
| 13 | C | 33 | 33 |
| 14 | C | 57 | 57 |
| 15 | C | 77 | 77 |
| 16 | C | 222 | 100 |
| 17 | C | 111 | 100 |
| 18 | C | 11 | 11 |
| 19 | D | 8 | 8 |
| 20 | D | 12 | 12 |
| 21 | D | 47 | 47 |
| 22 | D | 105 | 100 |
| 23 | D | 88 | 88 |
| 24 | E | 129 | 100 |
| 25 | E | 397 | 100 |
| 26 | E | 105 | 100 |
| 27 | E | 31 | 31 |
| 28 | E | 111 | 100 |
| 29 | E | 88 | 88 |
| 30 | F | 63 | 63 |
| 31 | F | 214 | 100 |
| 32 | F | 845 | 100 |
| 33 | F | 336 | 100 |
| 34 | F | 50 | 50 |
| 35 | F | 181 | 100 |
| 36 | G | 18 | 18 |
| 37 | G | 77 | 77 |
| 38 | G | 149 | 100 |
| 39 | G | 55 | 55 |
| 40 | H | 1,271 | 100 |
| 41 | H | 173 | 100 |
| 42 | H | 413 | 100 |
| 43 | H | 179 | 100 |
| 44 | H | 168 | 100 |
| 45 | D | 152 | 100 |

## Appendix B. Files and reproduction

- `scripts/lit_queries.py` (queries) · `scripts/lit_fetch.py dryrun|fetch` (resumable) · `scripts/lit_select.py` (dedup, quotas) · `scripts/lit_append.py` (append hand-read rows) · `scripts/lit_cite.py` (citation counts).
- `data/_cand_order.jsonl` is the reading order with regex hints; `data/_excluded.txt` lists dropped candidates with reasons.
