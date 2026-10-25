# 20. Deep Read: Full-Text Method Cards

**Branch:** `lakshit/literature-map` · **Started:** 2026-10-25 · **Builds on:** doc 19 (abstract-level map)

**What this is.** Doc 19 was built from abstracts only. This doc reads the most decisive papers **in full** (arXiv PDF text, including appendices where the arXiv version has them) and records what they actually do and do not test. PDFs were downloaded to a scratch folder and are **not committed**. Page or section references point to the arXiv version named on each card.

**Our approach, for comparison.** (1) Vision-RWKV-Tiny run on a phone NPU (quantized, Hexagon v81; doc 17), (2) "feature-trajectory physics": statistics of how the backbone's per-frame features move over time, (3) an rPPG (pulse-from-video) branch in an ensemble. Where a card says "we", it means this planned system; none of it is measured yet in the detection setting.

**Threat level** = how much the paper weakens a novelty claim we might make. High = it already does most of what we planned to claim. Medium = overlaps one pillar but leaves a clear, testable gap. Low = adjacent.

---

## Part A. Decisive papers (full read)

### A1. ReStraV: "AI-Generated Video Detection via Perceptual Straightening" (arXiv 2507.00583v4, Feb 2026; NeurIPS-style, code on GitHub)

**What they do.** For each video, take 24 frames from a 2 s window, resize to 224×224, pass through a frozen **DINOv2 ViT-S/14** and keep the last block's CLS + all 196 patch tokens (a 75,648-dim vector per frame). From this trajectory they compute the step distance d_i = ‖z_{i+1} − z_i‖ and the curvature θ_i = angle between consecutive displacement vectors. A 21-dim feature (first 7 distances, first 6 curvatures, mean/var/min/max of each) goes into a small classifier (best: a 64→32 MLP). The motivation is the neuroscience "perceptual straightening" idea: natural videos follow straighter paths in a good representation. Their own finding is subtler than the abstract: real videos have **lower mean curvature but higher curvature variance**, and the effect comes from DINOv2 straightening natural videos specifically (14 encoders compared, Fig. 2B; perceptually-inspired models straighten both and fail).

**Train/test data.** Training: 50k AI videos from VidProM (Pika, VideoCrafter2, Text2Video-Zero, ModelScope, Sora; 10k each) vs 50k natural videos from **DVSC2023** (a different source than the fakes), 50/50 split. Tests: VidProM vs 8 image detectors; VidProM seen/unseen/"future" (Sora) vs VideoSwin; GenVidBench Main and Plants tasks vs 9 video detectors; DeMamba one-to-many (train on one generator, test on 10); zero-shot Veo3 (200 vs 200); Physics-IQ matched pairs (2-alternative forced choice).

**Headline numbers.** In-distribution 94.17% acc / 98.63% AUROC (MLP). Unseen generators 89.45% acc / 97.32 mAP; "future" Sora 80.05% / 92.85 mAP (vs VideoSwin 60.70%). GenVidBench Main avg 93.01% (cross-generator: train Pika/VC2/T2VZ/MS, test MuseV/SVD/CogVideo/Mora), Plants 93.96%. DeMamba one-to-many: competitive with DeMamba (e.g. train Pika: R 0.735 / F1 0.827 / AP 0.797 vs DeMamba 0.757 / 0.726 / 0.817). **Veo3 zero-shot: 83.2% acc, 86.9% AUROC.** Physics-IQ 2AFC: 97.5% (Pika), 94.9% (Runway), 99.0% (Sora) using mean curvature alone, no training.

**Compute / latency / device.** 43.6 ms DINOv2 forward for a 24-frame batch + ~4.5 ms MLP ≈ **48 ms per video on an NVIDIA RTX 2080** (8 GB). No CPU, mobile or quantized numbers.

**Stated limitations.** Goodhart's law (generators could be trained to defeat the metric; suggest combining detectors); future generators may close the gap; invariant to time reversal; fairness bias inherited from DINOv2.

**What they do NOT test.** No compression, blur, resizing or re-encoding robustness at all. No face-swap or deepfake datasets. Scene cuts are only *counted* (PySceneDetect: 0.08 cuts per 2 s for natural, ≈0-0.10 for generators, App. C), not injected; camera motion is never analysed. The real and fake training videos come from different datasets (DVSC2023 vs VidProM), so a source/format confound is possible and not controlled (exactly the kind of leak VidAudit, doc 19, warns about). No low-FPR operating point. No quantization or edge device. Single 2 s window; they note longer windows help (AUROC ≈98% at 5 s).

**How we differ.** Same core signal family (geometry of per-frame feature trajectories in a frozen backbone). Our differences would be: a recurrent backbone (Vision-RWKV) instead of DINOv2, running INT8/W8A16 on a phone NPU; physics statistics beyond curvature/distance (e.g. second-order, as in D3); an rPPG branch; and robustness/confound testing they omit (compression, cuts, camera motion, source-matched real videos).

**Threat level: HIGH.** It already owns "trajectory curvature in a frozen self-supervised encoder detects AI video" with strong cross-generator and zero-shot results; our trajectory pillar is novel only through backbone, deployment and robustness, not through the signal itself.

### A2. D3: "Training-Free AI-Generated Video Detection Using Second-Order Features" (arXiv 2508.00701v2, Aug 2025; ICCV-style; one author affiliation is OPPO; code on GitHub)

**What they do.** Model motion as a second-order (Newtonian) system and use the second-order central difference as an "acceleration". Pipeline: encode frames with a frozen encoder (default **XCLIP-B/16**; also DINOv2, CLIP, ResNet-18, VGG-16, EfficientNet-B4, MobileNet-v3), take L2 distance between consecutive frame features (1st order), difference those (2nd order), and output the **standard deviation of the 2nd-order series** as the score. No training at all. Observation: real videos have more volatile 2nd-order features; generated videos are "flatter" (motivated with RAFT optical-flow "acceleration" visualisations).

**Train/test data.** No training for D3. Baselines trained on Youku-mPLUG real + Pika fake (DeMamba protocol). Test: 40 subsets across GenVideo (10), EvalCrafter (14), VideoPhy (10), VidProM (6). Input: up to 2 s, 8 fps, 10% crop, 224×224.

**Headline numbers.** mAP: GenVideo **98.46** (best baseline FID 88.07, DeMamba 81.66), EvalCrafter 98.87, VideoPhy 99.16, VidProM **88.46** (weak on Text2Video-Zero: AP 45.11, attributed to low-quality chaotic videos). First-order-only ablation drops sharply on harder sets (EvalCrafter 86.40, VidProM 80.61). Encoder ablation: MobileNet-v3 still gives 96.86 mAP on GenVideo, 89.50 EvalCrafter... but VidProM falls to ~74-81 for all encoders. Robustness on GenVideo (XCLIP): JPEG q=60 → 92.53 mAP; Gaussian blur σ=4 → 85.95 (MobileNet-v3 falls 96.86 → 84.38 under blur).

**Compute / latency / device.** RTX 4090 + EPYC CPU. 56 s per 1,000 videos with XCLIP-B/16 (≈56 ms/video), **40 s per 1,000 with MobileNet-v3**; they explicitly mention "localized deployment" with lightweight networks but give no phone measurement.

**Stated limitations.** Poor on very low-quality generators (T2VZ). Robustness depends on the encoder's feature stability (small CNNs degrade more under blur). Future work: other dimensions (colour, bitrate).

**What they do NOT test.** Only threshold-free metrics (AP, AUC); no fixed-threshold accuracy or low-FPR recall, which matters for a training-free score. No face deepfakes. No scene cuts or camera-motion controls. No video codec (H.264) re-encoding: robustness is per-frame JPEG and blur only. No source-matched real/fake check. No quantized or on-device run.

**How we differ.** D3 is the closest "physics + cheap encoder" baseline and directly shows MobileNet-class encoders keep most of the signal, which supports our edge thesis but also pre-empts "a small backbone suffices". Our differences: an RWKV backbone with a recurrent state; measured NPU latency and quantization effects on the 2nd-order statistic; video-codec and low-FPR evaluation; the rPPG branch.

**Threat level: HIGH.** Training-free second-order ("Newtonian") feature statistics with near-perfect AP and a lightweight-encoder ablation already occupy "cheap physics-motivated trajectory detector"; we must position as a deployment/robustness study rather than a new signal.
