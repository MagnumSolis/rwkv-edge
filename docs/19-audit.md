# 19-audit. Independent audit of the literature map (doc 19)

**Branch:** `lakshit/literature-map` · **Date:** 2026-10-25 · **Auditor:** a separate Claude session that did not build the map.
**Audited:** [`data/literature_map.csv`](../data/literature_map.csv) (270 rows) and [`docs/19-literature-map.md`](19-literature-map.md) §4 ("crowded vs open").
**Evidence used:** only the abstracts in [`data/arxiv_raw.jsonl.gz`](../data/arxiv_raw.jsonl.gz) (2,601 records), the same evidence the map was built from. I did not change the CSV or doc 19.

## Verdict (short version)

**Usable for related work, with conditions. Do not cite it as-is.**

- As a **reading list and landscape map** it is good. Every ID, title and year in the sample is correct. The judgement fields (`topic`, `one_line_reason`, and almost every `relevance_to_us`) are sensible and match the abstracts.
- As a **source of facts you would put in a paper**, two fields are not reliable enough: `datasets_named` (it sometimes lists *models* as if they were datasets) and `cross_dataset_reported` (inconsistent rules). Check these two fields against the abstract before using them.
- **9 of 60 sampled rows (15%) have at least one error.** The 95% interval is roughly 8% to 26%. Doc 19's own check found 1 in 20 (5%) and set "more than 2 in 20" (over 10%) as the point where the extraction should be redone. This audit is above that line. The errors fall in two fields, though, so a targeted re-pass of those two fields is enough. A full redo is not needed.
- **Doc 19 §4 ("crowded vs open"):** the overall picture holds up. All five rows stand. But two sentences are factually wrong (MambaQuant's "21% loss", "no rPPG paper reports on-device cost"), and several directly relevant papers are in the raw pool but missing from the map. Fix these before the table goes into a paper or a proposal.

An analogy: the map is like a well-organised library catalogue. The shelf labels (topic) and the short summaries (reasons) are right. On about one card in seven, though, a detail on the back (which datasets, whether the paper tested on unseen data) has been copied wrong. Use the catalogue to find books. Read the book itself before you quote a detail from it.

## 1. Method

- Sample: `random.seed(2026); random.sample(rows, 60)` over the CSV rows in file order. Reproduce with `python3 scripts/lit_audit_sample.py <out.txt>`. It prints the 60 IDs and writes each row next to its abstract.
- For each of the 60 rows I checked **all 14 fields** against the raw abstract. ID, title and year were checked by script (exact title match after normalisation, and year equal to the `published` year). The other fields were checked by reading.
- Grading rule: a field is an **error** when the abstract contradicts it, or when it breaks doc 19's own definitions (for example the §1 definition of `cross_dataset_reported = yes`, or the relevance rubric). A field is **debatable** when a reasonable reader could go either way. Debatable cases are listed but **not counted**.
- `citation_count` could not be checked independently. The Semantic Scholar batch API returned HTTP 429 (rate limited) on every attempt (8 retries with backoff, about 7 min). One value looks implausible and is flagged below.
- For §4 I read the abstract of every paper the table cites. I also searched all 2,601 raw abstracts (not just the 270 mapped rows) for counter-examples to each "open" claim.

## 2. Error count per field (60 rows)

| Field | Errors | Debatable (not counted) | Notes |
|---|---|---|---|
| arxiv_id | 0 | 0 | all 60 present in raw data |
| title | 0 | 0 | exact match after normalisation |
| year | 0 | 0 | equals `published` year |
| topic | 0 | 2 | audio-visual papers filed under temporal/motion/physics (S04, S34) |
| task | 0 | 0 | |
| method_family | 0 | 1 | S25 wording |
| datasets_named | **5** | 0 | systematic: models listed as datasets (4), one dataset not in abstract |
| metrics_or_results_named | 0 | 1 | S39 holds params/FLOPs (abstract has no accuracy numbers) |
| cross_dataset_reported | **3** | 4 | inconsistent use of yes / no / unclear |
| on_device_or_latency_reported | 0 | 0 | careful; always says "no numbers" when there are none |
| code_mentioned | 0 | 1 | S15 says "dataset available", which is not code |
| citation_count | not verifiable | 1 flagged | S16 (see §3.3) |
| relevance_to_us | **1** | 0 | S55 |
| one_line_reason | 0 | 0 | all 60 consistent with the abstract |
| **Total** | **9 errors in 9 rows** (of 780 checkable cells) | 9 | rows with ≥1 error: 9/60 = 15% |

## 3. Every error, with the correct value

### 3.1 Counted errors

| # | Sample | arXiv | Field | Map says | Correct value | Why |
|---|---|---|---|---|---|---|
| 1 | S07 | 2505.20297 (DiSA) | datasets_named | MAR, Harmon, FlowAR, xAR models | not stated (models: MAR, Harmon, FlowAR, xAR) | These are generator models, not datasets. The abstract names no dataset. |
| 2 | S30 | 2605.26175 (InfoQuant) | datasets_named | LLaMA-2 and other LLM families | not stated (models: LLaMA-2 and other LLM families) | Models, not datasets. |
| 3 | S47 | 2403.17154 (Edge AI deployment) | datasets_named | four computer-vision models (ResNet, ResNext, FCN, DUC) | not stated (models: ResNet, ResNeXt, FCN, DUC) | Models, not datasets. |
| 4 | S48 | 2605.28803 (HoloQ-VLA) | datasets_named | LIBERO; Pi-0.5, GR00T-N1.5 | LIBERO (models: Pi-0.5, GR00T-N1.5) | Pi-0.5 and GR00T-N1.5 are the quantized models. Only LIBERO is a dataset. |
| 5 | S32 | 2407.02763 (ADFQ-ViT) | datasets_named | ImageNet, COCO | ImageNet (detection/segmentation datasets not named) | The abstract never says COCO. That is an inference from "object detection, instance segmentation". |
| 6 | S46 | 2603.03806 (STAR) | cross_dataset_reported | no | yes | The abstract says the representation "transfers beyond in-distribution classification": COCO transfer plus "five ImageNet robustness benchmarks" (out-of-distribution). Doc 19 §1 counts out-of-domain evaluation as "yes". |
| 7 | S03 | 2110.15561 (PPG + AR) | cross_dataset_reported | yes | unclear | The abstract only says "better generalization" on "multiple deep forgery datasets". It does not mention cross-dataset, unseen-generator or out-of-domain testing. Doc 19 §5 itself admits that "yes" is generous in such cases. |
| 8 | S58 | 2610.06378 (MTOR) | cross_dataset_reported | yes | unclear | "Five benchmarks covering 46 generator variants". No unseen-generator or cross-dataset split is stated. "Generalizable" appears only in the title. |
| 9 | S55 | 2401.10113 (LIPINC) | relevance_to_us | 1 | 2 | A detector built on temporal inconsistency (mouth region, adjacent frames and whole video). Under the rubric it is at least "adjacent" (2), not "background" (1). The map rates the similar lip-trajectory detector LADDER as 3 and puts it in the top 30. |

### 3.2 Debatable (listed for transparency, not counted)

| Sample | arXiv | Field | Map says | Alternative | Note |
|---|---|---|---|---|---|
| S04 | 2603.08483 (X-AVDT) | topic | temporal_motion_physics | deepfake_face_detection | Audio-visual detector using DDIM inversion. "Speech-motion alignment" is only loosely about motion. |
| S34 | 2604.26453 (AMDD) | topic | temporal_motion_physics | deepfake_face_detection | Audio-visual attribution. "Physical coupling" is one sentence of motivation. |
| S25 | 2410.23663 (DIP) | method_family | directional inconsistency diffusion transformer | transformer with direction-aware attention + "inconsistency diffusion" decoder + STI loss | The current wording reads as if DIP were a diffusion model. It is not. |
| S28 | 2412.20704 (HFI) | cross_dataset_reported | yes | unclear | Training-free, so every generator is unseen by construction. But the abstract does not state a cross-dataset test. |
| S43 | 2607.21776 | cross_dataset_reported | yes | unclear | The main protocol is a subject-independent split inside Celeb-DF++. The only shift between domains is the DeepFakesON-Phys reproduction (legacy face-swap to talking-face). |
| S01, S06 (and others) | 2209.09111, 2605.17133 | cross_dataset_reported | unclear | no | Systemic: when an abstract does not mention cross-dataset testing, the map sometimes writes "no" (S02, S19, S45) and sometimes "unclear" (S01, S06, S16, S51). No rule separates the two. |
| S15 | 2510.10053 (DREAM) | code_mentioned | dataset available (GitHub) | not stated (dataset released) | Releasing a dataset is not releasing code. The wording is honest, though. |
| S39 | 2104.07419 (TransRPPG) | metrics_or_results_named | 547K parameters, 763M FLOPs | not stated (no accuracy numbers) | These are cost numbers, not results. They already appear in the on-device field. |

### 3.3 Flagged but not verifiable

- **S16, 2609.26274 (CrossAtt-VFD), citation_count = 21.** The paper was published 2026-08-17, so 21 citations in about 9 weeks would be unusual. I could not confirm or refute this (Semantic Scholar 429). Recheck it before quoting.
- **Related doc-19 text error (verifiable from the CSV alone).** Doc 19 §1 says "2026 papers show 0-4 [citations] simply because they are new". The CSV contradicts this: 2026 rows include 21 (2609.26274), 15 (2601.11035), 11 (2606.13054), 9, 8, 8, 7 and 6.

### 3.4 Patterns behind the errors

1. **Models entered as datasets** (4 of 5 `datasets_named` errors). This happens only in quantization and generation papers, where the "test bed" is a model. In the sample, 4 of the 9 rows from `quantization_ondevice` + `flow_matching_ar` are affected. Fix: re-pass `datasets_named` for those two topics (50 rows).
2. **`cross_dataset_reported` has no consistent rule.** Doc 19 defines only "yes". In practice "yes" is sometimes given for "generalization" claims alone (S03, S58), "no" is missed for an explicit out-of-distribution test (S46), and "no" and "unclear" are used interchangeably when nothing is mentioned. Fix: use three values with written definitions. "yes" = the abstract explicitly names a cross-dataset, unseen-generator or out-of-distribution test. "not mentioned" = nothing is said. "claims generalization only" = what it says. Then re-pass all 270 rows (the field is quick to check).
3. **Audio is treated inconsistently in relevance.** S29 (distance-speech physics, needs audio) gets 3. S04, S27 and S34 (audio-visual) get 1, with "audio" as the reason. Both can be defended under the rubric, but the rule should be written down.

## 4. Doc 19 §4 ("crowded vs open"): are the statements supported?

For each row I read the abstract of every cited paper, then searched the full raw pool of 2,601 records for counter-examples.

| Pillar | Doc 19 status | Audit finding | Verdict |
|---|---|---|---|
| Feature-trajectory physics | Crowded | All cited papers exist in the map, and their abstracts support the description: ReStraV (DINOv2 curvature, 98.63% AUROC on VidProM), D3, NSG-VD, ATSS, CMTA, MTOR, SPLIT (FPR 0.1%), MotionPhys, MAST (compact semantic trajectories). The claim that "ATSS, CMTA and MTOR share a GitHub owner" is verified: all three point to `github.com/hwang-cs-ime/...`. **Two over-reaches:** (a) HAAD (2605.04405) is an *image* detector, and its "trajectory" is a simulated Hamiltonian dynamics path in latent space, not a trajectory over time. (b) MotionPhys (optical flow) and NSG-VD (a pre-trained diffusion model) are not "on a frozen backbone". **Omissions that make the "crowded" case stronger:** the raw pool contains, but the map leaves out, RIFT 2609.00742 ("Representation Inconsistency Forensics on Trajectories", manifold trajectories, 97.87% unseen-generator detection), TRACE 2609.25775 (velocity trajectories under a flow-matching video model) and MPF-Net 2601.21408 (micro-temporal fluctuations). None of them appears in `_excluded.txt`; they simply were not chosen as candidates. | **Supported.** Remove HAAD from the list or relabel it, and add RIFT, TRACE and MPF-Net. |
| Vision-RWKV as detector backbone | Open | Verified over the **whole 2,601-record pool**, not just the map: the only abstracts that mention both RWKV and forgery, manipulation or forensics are MG-RWKV (2607.00902, temporal localization in audio-visual content) and EfficientIML (2509.08583, image manipulation localization). No abstract describes an RWKV real/fake classifier. WMamba, DeMamba and the Vision-Mamba AIGI study (2605.14799) are in the map as described. | **Supported** (within the pool searched). |
| Quantized / NPU deployment | Mostly open | DeFakeQ: "no numbers in abstract" is correct (it claims real-time mobile deployment without figures). LADDER's 7.2x real time on one CPU core is correct. Quamba, FEMBA (PTQ about -30%, QAT fixes it) and RWKVQuant are correct. **Error:** "MambaQuant: 21% loss at W8A8" gets the paper wrong. The 21% is *QuaRot's* drop on Vim-T, which MambaQuant cites as motivation. MambaQuant itself reports **under 1% loss at W8A8**. Doc 19's own top-30 row #29 states this correctly. **Omission:** SFake 2409.10889 ("Shaking the Fake", real-time deepfake detection on a smartphone with active vibration probes, "faster process speed, lower memory") is in the raw pool but not in the map. It reports no ms figures and does not use an NPU, so the open niche ("measured video-detector latency on a phone NPU") still stands, but SFake should be cited as the nearest neighbour. | **Supported in substance**, but one sentence is wrong. Correct it to: "existing PTQ (QuaRot) loses 21% on Vim-T at W8A8; MambaQuant recovers to <1%". |
| rPPG in an ensemble | Moderately crowded (faces), open (generic AI video) | The cited ensembles (UMCL, Aletheia, DF-MoE, 2501.11927, 2609.12668, 2609.22284) exist and are described correctly. DF-MoE is audio-visual and uses heart rate as one of eight cues, which counts as "rPPG + X" only loosely. **Error:** the claim "No rPPG paper reports on-device cost (except MMRPhys' browser demo and LQ-rPPG's MACs)" is contradicted by a row in the map itself: **TransRPPG 2104.07419** reports 547K parameters and 763M FLOPs and calls itself "promising for mobile-level applications". It is a 3D-mask presentation-attack detector, not a deepfake detector, but it is an rPPG paper with a stated compute cost. | **Mostly supported.** Fix the on-device sentence by adding TransRPPG. |
| Flow matching / FlowAR / HOFAR | Generation crowded, detection empty | Verified over the whole pool: no abstract detects FlowAR- or HOFAR-generated video. D³QE (2510.05891) detects AR-generated *images* with cross-AR-model generalization, as stated. HOFAR's abstract has no numbers, as stated. **Nearest neighbour missing:** TRACE 2609.25775 uses a *pretrained flow-matching video model* as a forensic probe. It does not detect FlowAR output, so the "empty" claim stands, but a reviewer would expect it to be cited. | **Supported.** Add TRACE as the nearest neighbour. |

**Cross-cutting points 1-4 in §4.** (1) "Converging on too smooth / too regular" is supported, and RIFT and MPF-Net make it stronger. (2) The VidAudit figures (LOGO AUC 0.998 falling to 0.529 under audit) and Deepfake-Eval-2024 (video AUC about -50%) match their abstracts. (3) The advice to treat rPPG as face-only is supported. (4) "Almost no detection paper reports measured on-device latency" is supported in the map (only LADDER), with SFake as an unmapped near-exception.

## 5. What to fix before using the map for related work

1. Correct the two wrong sentences in doc 19 §4: MambaQuant's 21%, and the rPPG on-device claim (TransRPPG). Correct the "2026 papers show 0-4" sentence in §1.
2. Add RIFT (2609.00742), TRACE (2609.25775), MPF-Net (2601.21408) and SFake (2409.10889) to the map. All four are already in `arxiv_raw.jsonl.gz`.
3. Re-pass `datasets_named` for the `quantization_ondevice` and `flow_matching_ar` rows (50 rows). Write models as "(models: ...)".
4. Redefine `cross_dataset_reported` with written rules and re-pass all 270 rows.
5. Before citing any paper's citation count, recheck it (Semantic Scholar was unreachable for this audit, and S16 looks wrong).
6. Doc 21 (landscape summary) repeats some §4 claims. It was outside this audit's scope, so check it against the same fixes.

These fixes belong to the map's owner. This audit did not edit the CSV, doc 19 or doc 21.

## 6. Limits of this audit

- The evidence is abstracts only, the same as the map, so a row can match its abstract and still be wrong about the paper.
- With 60 of 270 rows, the error-rate estimate is about 15% with an interval of roughly 8-26%. Field-level counts (for example 3 cross-dataset errors) are small numbers.
- The "debatable" calls are my own judgement. Another auditor might count some of them as errors. Counting all of them would give 9 + 9 = 18 flagged cells in 18 rows (30%).
- Citation counts were not verified (HTTP 429 from Semantic Scholar throughout).
