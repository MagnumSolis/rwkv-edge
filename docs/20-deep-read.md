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

### A3. NSG-VD: "Physics-Driven Spatiotemporal Modeling for AI-Generated Video Detection" (arXiv 2510.08073v2; NeurIPS 2025; code on GitHub)

**What they do.** Treat a video as a probability density p(x, t) evolving in time and apply the continuity (mass-conservation) equation. Assuming the divergence term is small ("incompressible flow"), they define a **Normalized Spatiotemporal Gradient** NSG = ∇ₓlog p / (−∂ₜlog p + λ). The spatial score ∇ₓlog p comes from a **pre-trained image diffusion model** (OpenAI guided-diffusion, 256×256 unconditional, timestep 5/1000); ∂ₜlog p is approximated with brightness constancy as score · (frame difference). The detector computes a **deep-kernel MMD** between the test video's NSG features and a reference set of 100 real videos; the kernel (one Swin layer, 0.25 M trainable parameters) is trained on real vs fake. Threshold τ = 1. A Gaussian-data theorem bounds NSG distance as a function of distribution shift.

**Train/test data.** 8 frames per video. Train: 10k Kinetics-400 real + 10k Pika (or SEINE) fake; imbalanced variant 10k real + 1k SEINE. Test: GenVideo, MSR-VTT real vs 10 generators (ModelScope, MorphStudio, MoonValley, HotShot, Show-1, Gen2, Crafter, Lavie, Sora, WildScrape). So the test real domain (MSR-VTT) differs from the training real domain (Kinetics), which is a genuine cross-real test.

**Headline numbers.** Train Pika: avg Recall 88.02, Acc 91.46, F1 90.87, AUROC 96.14 (DeMamba 72.02 / 84.21 / 80.12 / 93.88). Train SEINE: Recall 97.13 but **Accuracy only 86.05** and AUROC 95.46. High recall with lower accuracy implies many real videos are flagged (rough specificity ≈ 75%; my inference from their numbers, not stated). Sora recall 78.6-94.6% vs DeMamba 42.9-48.2%. Ablation: spatial score alone F1 83.40, temporal alone 66.97. Reference-set ablation: needs in-domain real coverage (accuracy 77.8% when the reference set has no MSR-VTT videos vs 86.1% with full coverage).

**Compute / latency / device.** RTX 3090. **0.36 s per video at 256×256** (DeMamba 0.031 s); 0.12 s at 128×128 and 0.03 s at 64×64 with AUROC 94.15 / 90.27. 527 M total parameters (the diffusion model). Needs a stored reference set of real videos at test time.

**Stated limitations.** Incompressible-flow assumption may fail for highly dynamic or discontinuous motion; depends on the diffusion model's quality and domain; diffusion cost makes it unsuitable for large-scale real-time use; suggests pruning/quantization of the diffusion model as future work.

**What they do NOT test.** No compression, blur or re-encoding robustness at all. No cuts or camera-motion analysis (and the brightness-constancy/small-motion assumption is exactly what cuts and fast pans break). No faces/deepfakes. No low-FPR metric; only 8 frames. No newer generators (no ViF-Bench/Veo/Kling). No on-device or quantized run.

**How we differ.** Their "physics" lives in a diffusion model's score field, which is far too heavy for a phone and needs a real-video reference bank; ours would be cheap statistics on an RWKV feature trajectory computed on the NPU. They are the paper that owns the phrase "physics-driven AI-generated video detection" at a top venue, so our wording must be careful.

**Threat level: MEDIUM.** Owns the "physics-driven" label (NeurIPS 2025) but with a diffusion-score method that is the opposite of edge-friendly and untested on robustness; it constrains our wording more than our method.

### A4. SPLIT: "Training-Free AI-Generated and Partially Edited Video Detection via Spatial Patch-Level Incoherence and Temporal Roughness" (arXiv 2607.02886v1, Jul 2026; POSTECH; code on GitHub)

**What they do.** Training-free score on **patch tokens** of a frozen encoder (default XCLIP-B/16; also CLIP, DINOv2, ResNet-18, VGG-16, EfficientNet-B4, MobileNet-v3). Two signals: **Two-step Temporal Roughness** TTR(n) = log₂ L₁(n) − log₂ L₂(n), comparing each patch's accumulated 1-step path length to a normalized 2-step chord length (equal for constant velocity; larger when the trajectory is jagged); and **Local Spatial Motion Incoherence**, the mean spatial gradient of the patch "motion field" Pₜ₊₁ − Pₜ. Score = TTR⁸ · LSMI. Threshold set on **real videos only** for a target FPR. They also propose "cross-real threshold transfer": calibrate on one real set (ROVI or MSR-VTT), test on the other, report the harmonic mean.

**Train/test data.** No training. Same input as D3 (≤2 s, 8 fps, 10% crop, 224×224). Tests: FakeParts (7,252 real ROVI; 64,253 fakes: T2V, TI2V, inpainting, outpainting, interpolation, extrapolation, faceswap, style change), GenVideo (10k MSR-VTT real; 8,588 fakes, 10 older generators), ViF-Bench (3,650 fakes from 19 2024-25 generators incl. Sora-2, Wan2.2, Kling, Veo-class systems). Supervised baselines trained on GenVideo-100K.

**Headline numbers (Fake Recall at FPR = 0.1%, cross-real).** FakeParts overall **74.45%** (95% CI 72.4-76.1) vs ReStraV 35.67%, D3 2.28%. GenVideo **85.16%** (ReStraV 45.52%, D3 5.47%). ViF-Bench **84.52%** (ReStraV 33.93%, D3 0.97%). At FPR 5%: 89.7 / 97.4 / 98.5. Hardest category: inpainting (2.48% at 0.1%). AUROC: FakeParts 96.16, GenVideo 98.99, ViF-Bench 99.35, while D3 has AUROC 92-98 yet near-zero recall at 0.1% FPR, which is their argument against AUROC. Cross-real FPR drift: ReStraV's threshold calibrated on ROVI gives **66% actual FPR on MSR-VTT** at a 5% target (ReStraV is badly real-domain-sensitive); SPLIT stays near target. Patch tokens vs CLS: +14 points at 0.1% FPR. Encoder ablation: MobileNet-v3 still 49.8 / 67.2 / 61.1% at 0.1% FPR (FakeParts / GenVideo / ViF).

**Robustness.** FakeParts at 0.1% FPR: JPEG q=90 70.45%, q=80 64.40%, blur σ=2 55.42%, vertical flip 66.92%.

**Compute / latency / device.** RTX A6000. Cost is essentially the encoder forward pass ("matches D3's runtime"); exact ms only shown in a log-scale figure (D3 alone ≈56 ms/video with XCLIP on an RTX 4090, from the D3 paper). No mobile measurement.

**Stated limitations.** In the method text: TTR is "a statistical patch-level cue, not a necessary property of every fake clip"; real videos also show roughness under **cuts, shake or abrupt motion**, handled only by real-only threshold calibration. Inpainting remains hard. No separate limitations section.

**What they do NOT test.** No video-codec (H.264/H.265) re-encoding; only per-frame JPEG/blur/flip. No explicit cut-injection or camera-shake experiment despite naming them as failure sources. No face-swap benchmark beyond FakeParts' faceswap category. No quantized or on-device run (though CNN encoders are tested).

**How we differ.** This is the closest existing paper to our trajectory pillar: frozen backbone, patch-level trajectory roughness, training-free, strict-FPR evaluation, encoder-agnostic. Remaining differences: a recurrent (RWKV) backbone whose hidden state could carry the trajectory statistic across frames on-device; measured NPU latency and INT8 effects; codec re-encoding, cut and camera-motion stress tests; an rPPG branch.

**Threat level: HIGH.** It already delivers training-free, patch-level, encoder-agnostic trajectory roughness with ultra-low-FPR evaluation and cross-real calibration, and beats ReStraV and D3 by large margins; any trajectory claim of ours must be benchmarked against SPLIT, not D3.

### A5. MotionPhys: "Detecting AI-Generated Videos via Physical Consistency of Optical-Flow Trajectories" (arXiv 2608.20770v1, Aug 2026; CASIA; no code link in the paper)

**What they do.** No neural backbone for the signal. Sample **48 frames** over the whole video, initialise points (Shi-Tomasi corners + a regular grid), track them with **pyramidal Lucas-Kanade optical flow** inside clips of 8, 12 and 24 frames. For each 2-D image-plane trajectory compute curvature (|vₓa_y − v_ya_x|/‖v‖³), angular velocity (angle between consecutive unit velocities) and **jerk** (third difference). Summarise each sequence with 8 statistics, then aggregate over trajectories with 7 statistics, giving a **504-dim** vector per video, classified with **LightGBM**.

**Train/test data.** GenBuster++ (official protocol: train on GenBuster, test on GenBuster++). AIGVDBench official cross-generator protocol: **train on Open-Sora only**, test on ~19 other I2V/T2V/V2V generators.

**Headline numbers.** GenBuster++: overall acc **78.5%** (real 84.2, fake 72.8) vs BusterX++ (an MLLM) 76.6%; AUC 87.37. AIGVDBench average AUC **84.8** (DeCoF 82.6, DeMamba 81.0, X3D 84.1); strong on some generators (Pyramid Flow, Hunyuan ~99) and weak on others (60-78). Ablations: each feature alone ≈ 74% acc / 80-81 AUC; all three 78.5 / 87.4; all three scales better than one. Dropping or replacing 50% of trajectories barely changes results.

**Compute / latency / device.** Called "lightweight" throughout, but **no runtime, hardware or latency number is reported**. LK tracking and LightGBM are CPU-friendly in principle.

**Stated limitations.** Only 2-D image-plane motion; no depth, object interaction or contact modelling.

**What they do NOT test.** **Camera motion is never discussed**, although raw image-plane LK trajectories mix object motion with camera pans, zooms and shake (no ego-motion compensation). No scene-cut handling, even though tracking runs through whole-video samples. No compression, resizing or frame-rate change robustness. No faces/deepfakes. No low-FPR operating point. Absolute numbers are modest (84.8 AUC cross-generator).

**How we differ.** Same physics vocabulary (curvature, angular velocity, jerk; inertia and smoothness), but in **pixel-space point tracks**; ours would compute such statistics in a learned feature space (RWKV states/tokens), which is less sensitive to camera motion and texture, and runs as one network on an NPU. Their weak spots (camera motion, cuts, compression) are exactly the controls we planned to run.

**Threat level: MEDIUM.** It claims "physical motion consistency via trajectory curvature/jerk" for AI-video detection in 2026, so the phrase is taken; but the numbers are moderate, efficiency is unmeasured, and camera motion is unaddressed.

### A6. HAAD: "Detecting Deepfakes via Hamiltonian Dynamics" (arXiv 2605.04405v1, May 2026; NUS/Shandong/HIT; IEEE-style)

**What they do.** **Single-image** detector, not video. Patch features from **CLIP ViT-L/14** form a spatial graph; a learnable potential V(q) combines a graph-Laplacian smoothness term and a Lambertian-shading consistency term. Starting from rest (p₀ = 0), a **4-step symplectic Euler rollout** of Hamilton's equations is run in this latent space, with a learned mass matrix. Two statistics of the simulated rollout, Hamiltonian **action** S and energy **dissipation** D, feed a classifier; losses push real images to low S + D. "Trajectory" here means a simulated optimisation path in latent space, not motion over time.

**Train/test data.** Deepfakes: train FF++ (c23), test Celeb-DF++, CDF-v2, DFD, DFDC, DeepFakeForensics-1.0, WildDeepfake, FFIW (8 frames per video, scores averaged) and DF40 cross-manipulation. AI images: GenImage (train SDv1.4, test 8 generators).

**Headline numbers.** Cross-dataset average AUC **0.921** (CDF++ 0.878, CDF-v2 0.963, DFD 0.975, DFDC 0.868, DFo 0.979, WDF 0.851, FFIW 0.932) vs Effort 0.894. DF40 cross-manipulation 0.944. GenImage average acc 0.931 (Effort 0.894, DRCT 0.881). Ablation: the rollout adds ~+1.2-3 pp over static potential features; ResNet-50 backbone gains +12.3 pp (0.683 → 0.806).

**Robustness.** CDF-v2 AUC: JPEG Q=70 0.925, Q=50 0.904, blur σ=3 0.882, noise 0.857 (worst-case drop 0.106, smaller than Effort's 0.147).

**Compute / latency / device.** H100. CLIP ViT-L/14 backbone 11.5 ms / 2,450 MB; HAAD adds 2.5 ms / 35 MB (RK4 alternative 45 ms). No mobile numbers; the ViT-L backbone is the cost.

**Stated limitations.** Hypothesis is distributional, no per-sample guarantee; arms race with generators; false positives carry legal risk, so use as decision support.

**What they do NOT test.** No temporal information at all (video scores are frame averages), so no AI-generated video, no motion, no cuts or camera motion. No small or quantized backbone besides ResNet-50/ViT-B.

**How we differ.** Different signal: an energy-landscape probe on a single frame's features, versus our temporal trajectory of features across frames. It is a citation for "physics-inspired trajectory statistics" wording but not for video dynamics. A per-frame stability probe could even be a complementary ensemble member.

**Threat level: LOW.** Shares vocabulary ("Hamiltonian", "trajectory", "physics-inspired") but works on single images with a ViT-L; it does not touch temporal or on-device detection.

### A7. DeFakeQ: "Enabling Real-Time Deepfake Detection on Edge Devices via Adaptive Bidirectional Quantization" (arXiv 2604.08847v1, Apr 2026; NTU Digital Trust Centre)

**What they do.** A post-training quantization recipe for **image-level face-deepfake detectors**. (1) Horizontal Adaptive Quantization: per-layer importance = |weight| × input-channel activation energy (L2 over a 256-image calibration set); important layers get 8-bit, others 3/4-bit. (2) Vertical Efficient Feature Fine-Tuning: randomly restore a small subset of channels per block to FP32 and fine-tune with a progressive contrastive loss against the FP model. Per-channel asymmetric weights, per-tensor asymmetric activations.

**Train/test data.** Detectors trained on FF++; calibration 256 FF++ images; test on DFD, CDF-v1, CDF-v2, DFDC, DFDCP. Detectors quantized: DeiT-T/S/B, ViT-S/B, Swin-S/B, LSDA, NPR, UCF, Wavelet-CLIP. Baselines: BRECQ, AdaLog, FIMA-Q, plus distillation, NAS, pruning and low-rank methods.

**Headline numbers.** Reported as "accuracy (AUC)" (the metric naming is inconsistent in the paper). Example, ViT-Base: DFD 78.1 vs FP 86.7; CDF-v1 76.4 vs 83.7; CDF-v2 74.7 vs 81.9; DFDC 67.2 vs 73.6, i.e. roughly **88-92% of FP performance**, while BRECQ/AdaLog/FIMA-Q lose 12-35 points. Swin-Base storage 334.8 MB → **31.8 MB (90.5% compression)**. Ablation: HAQ alone +3.7-9.2, VEFT alone +5-11, both +14.5-23.2 over plain quantization.

**Compute / latency / device.** "Android mobile phones", **phone model, SoC, runtime (CPU/GPU/NPU) and which detector was deployed are not stated**. Latency is given three ways: ≤50 ms per image, "around 35 ms" (Fig. 4 caption), and an **average of 25 ms per frame at 87 mW**. Motivating claim: an Xception detector takes 350 ms on a high-end mobile SoC (source not given).

**Stated limitations.** Only mobile phones tested (no IoT/gateways); not evaluated under low light or occlusion.

**What they do NOT test.** No temporal modelling (single images/frames), so no AI-generated video and no motion cues. No robustness to compression or re-encoding. No NPU-specific issues (operator support, fixed-point accumulation, mixed 3/4/8-bit kernels on real accelerators); the 3-bit layers would not run natively on most phone NPUs, and the paper does not say how they were executed. No comparison against simply using a small FP16 backbone.

**How we differ.** They quantize existing heavy face detectors and report storage plus one under-specified phone demo. We would run a recurrent video backbone on a named NPU (Hexagon v81) with measured latency, standard INT8/W8A16 schemes the hardware actually supports, and temporal and rPPG cues; and we target AI-generated video, not only face swaps.

**Threat level: MEDIUM.** It owns the claim "first quantization framework for real-time on-device deepfake detection", so we cannot claim "first on-device deepfake detector"; but the deployment evidence is thin and image-only, leaving "measured NPU deployment of a temporal video detector" open.

### A8. LADDER: "Landmark-Only Lip-Sync Deepfake Detection Across Generators and Languages" (arXiv 2604.16808v5, Oct 2026; two authors)

**What they do.** Uses only the **vertical trajectories of 64 MediaPipe lip landmarks**, no pixels or audio. Every trajectory is **resampled to 25 fps**, cut into 1 s windows (stride 5). Key quantity: the "derivative ladder" σ⁽ᵏ⁾ = std of the k-th difference (position, velocity, acceleration, jerk). Slope features s = log σ⁽ᵏ⁾ − log σ⁽⁰⁾. A 0.31 M-parameter detector (1-D CNN + MLPs + gate) is fused with a **training-free prior score**: the mean of the slope features standardized on real videos only (fixed direction, w = 1).

**Two findings that matter beyond lip-sync.** (1) **Frame rate is a confound** whose direction flips across datasets/languages (PolyGlotFake: real-minus-fake share of 30 fps videos from +36 to −77 points); without resampling, per-language AUC correlates with it (r = 0.69 → 0.215 after resampling). Resampling costs 0.05-0.07 AUC. (2) **Motion amplitude does not transfer across generators** (some move the mouth more than real speakers, IP-LAP less), but the **ratio of high-order to low-order motion energy is higher in fakes for all five generators** (σ⁽³⁾/σ⁽⁰⁾ ratio 1.12-1.48). A learned or validation-selected direction transfers worse than the fixed physics-motivated one.

**Train/test data.** AVLips (4 generators) → LipSyncTIMIT (5 generators, 3 unseen; H.264 CRF 23 and 40). FakeAVCeleb (Wav2Lip family only) → PolyGlotFake (7 languages).

**Headline numbers.** LipSyncTIMIT AUC **0.925 (CRF 23)** vs retrained Xception 0.929; **0.738 (CRF 40)** vs 0.674. PolyGlotFake mean **0.850** (0.798 Russian to 0.960 Japanese). In-domain 0.991 vs 0.710 cross-domain shows in-domain AUC predicts little. Robustness (mean AUC): blur σ=3 0.883 vs Xception 0.579; CRF 32 0.894; downscale ×4 0.895; noise 20 is the hardest (0.653). **Thresholds do not transfer**: a 1% FPR threshold becomes 20.8-34.8% FPR on LipSyncTIMIT and 34.8-77.6% across languages; recalibrating on **20 unlabeled real videos** brings it to ≤3.5%. At 1% FPR, Diff2Lip recall falls from 84% to 22% and IP-LAP to 0%, which AUC hides.

**Compute / latency / device.** One core of an AMD Ryzen 7 9700X: **138 ms per second of video (7.2× real time)**, 98% of it in MediaPipe landmark extraction. 256 numbers per window leave the device. No phone or NPU measurement.

**Stated limitations.** Heavy compression (CRF 40) and strong noise; one landmark extractor; no occlusion or large head pose; one generator family in FakeAVCeleb; three seeds; generators with high-order smoothness losses may weaken the signal.

**What they do NOT test.** Only lip-sync; face swap and fully generated video are out of scope (face-swap-only fakes score 0.552 with their prior, by design). No faceless content. No mobile hardware.

**How we differ.** Different input (landmarks vs learned features) and threat model (lip-sync vs AI video/face swap). But it is the best published template for our physics pillar: **a derivative-order energy ratio on trajectories, standardized on real videos only, with frame-rate normalisation and real-only threshold recalibration**. We should adopt its controls (fps resampling, real-only calibration, FPR reporting) and cite its finding that amplitude-type cues do not transfer.

**Threat level: MEDIUM-LOW.** It occupies "tiny, CPU-real-time, trajectory-derivative deepfake detector with cross-generator and robustness results" for lip-sync only; it does not cover AI-generated video, learned-feature trajectories or NPU deployment, but reviewers will expect us to match its evaluation rigour.

### A9. MG-RWKV: "Multi-Grained Context-Aware RWKV for Temporal Forgery Localization" (arXiv 2607.00902v1, Jul 2026; Tsinghua/Soochow)

**What they do.** Temporal forgery **localization** (find the start/end of manipulated segments in long, untrimmed audio-visual sequences), not clip-level real/fake classification. Input is a sequence of **pre-extracted features** (TSN visual, BYOL-A audio), not pixels. Backbone: stacked **bidirectional RWKV-7** blocks (separate forward/backward parameters) with a Multi-Granularity Mixture of Experts (BiRWKV branches at dilation 1, 2, 4; top-2 routing from mean+max pooled activations), an FPN, ActionFormer-style anchor-free heads, and a cross-granularity consistency loss applied only in authentic regions.

**Train/test data.** In-domain train/test on each benchmark: Lav-DF (audio-visual deepfakes on VoxCeleb2), TVIL (video inpainting on YouTube-VOS), Psynd (audio voice cloning), and AV-Deepfake1M (supplementary). **No cross-dataset evaluation.**

**Headline numbers.** Lav-DF mAP **87.29** (AP@0.95 38.47 vs UMMAFormer 37.61; AP@0.5 98.92). TVIL AP@0.95 **71.31** vs 62.43. Psynd AP@0.95 90.09 vs 79.87. AV-Deepfake1M AP@0.5 87.60 / AP@0.95 24.53 vs DiMoDif 86.93 / 5.43 (DiMoDif keeps higher recall). **RWKV-7 vs Mamba backbone, same setup: 82.43 vs 80.15 mAP on Lav-DF**, at 34.3 vs 32.8 ms and 199 vs 187 MB.

**Compute / latency / device.** RTX 3090. Full model **73.4 ms**, 274 MB, 56.2 M parameters per Lav-DF sequence (baseline uni-directional RWKV 34.3 ms); feature extraction (TSN, BYOL-A) is excluded from these numbers. Linear FLOPs/memory vs sequence length shown in a figure. No mobile or quantized run.

**Stated limitations.** No limitations section. The supplementary notes visual-only methods collapse on AV-Deepfake1M (audio is essential there) and that MG-RWKV trades recall for precision.

**What they do NOT test.** No AI-generated (text-to-video) content; no clip-level detection; no cross-dataset or unseen-generator transfer; no compression robustness; no edge deployment; RWKV sees frozen features, not raw frames.

**How we differ.** Both use RWKV for forensics, but MG-RWKV is a server-side localization head on top of frozen features; ours would use **Vision-RWKV as the frame encoder itself**, quantized on a phone NPU, for clip-level AI-video/deepfake detection. Useful to us: it is published evidence that **RWKV-7 beats Mamba in a forgery task under identical settings**, and that RWKV's data-dependent decay suits "smooth context with abrupt anomalies".

**Threat level: LOW.** Different task (temporal localization), different input (pre-extracted features), no edge or generalization claims; it supports, rather than pre-empts, "RWKV for video forensics".

### A10. EfficientIML: "Efficient High-Resolution Image Manipulation Localization" (arXiv 2509.08583v1, Sep 2025; NYU/Zhejiang; short ICASSP-style paper)

**What they do.** Pixel-level **image** manipulation localization (where in a still image was something inpainted/spliced). Builds on IML-ViT, replacing the ViT with **EfficientRWKV**, a three-stage backbone derived from **Vision-RWKV6**: each block splits channels into a global branch (Vision-RWKV6 recurrent attention), a local depthwise-conv branch and an identity branch; multi-scale decoder with edge-aware losses. Backbone pre-trained 1,000 epochs on ImageNet-1K with DeiT-style distillation (TResNet-L teacher). Also releases **SIF**, 1,228 Stable-Diffusion-2 inpainted images at ~1800×1200.

**Train/test data.** (1) Train CASIA v2, test CASIA v1, Columbia, Coverage, NIST16, IMD, CIMD (a cross-dataset protocol for image forensics). (2) SIF 6:1 split, at 1024² and 2048².

**Headline numbers.** CASIA-trained average pixel-F1 **42.6** (SHViT 38.3, MVSS 33.9, ViT-S 17.7), AUC average 83.2. SIF 2048²: F1 **78.0** vs PSCC 65.0. Ablation: EfficientRWKV vs ViT-S backbone F1 57.6 vs 23.8 on SIF; distillation pre-training +4.3 F1.

**Compute / latency / device.** 19.8 M parameters; **21.7 GFLOPs at 1024²** (SHViT 95.6, MVSS 654.3) and **86.7 GFLOPs at 2048²**; 58.5 img/s at 1024² and 23.0 img/s at 2048². **Hardware for the throughput numbers is not stated.** No mobile/quantized run, although "on-device" is used as motivation.

**Stated limitations.** None stated.

**What they do NOT test.** No video or temporal signal; no real/fake classification; no compression or resizing robustness; no hardware-specific latency.

**How we differ.** Same backbone family (Vision-RWKV) applied to forensics with an efficiency motivation, but for still-image localization on a GPU; ours targets video detection on an NPU with temporal statistics. It is useful prior evidence that a Vision-RWKV backbone transfers to forensic tasks and is FLOP-efficient at high resolution.

**Threat level: LOW.** Image-only localization with no deployment measurement; it supports "Vision-RWKV is a good forensic backbone" and does not pre-empt any temporal or on-device claim.

---

### Part A summary: what the full texts changed versus doc 19 (abstract level)

| Paper | Abstract-level impression (doc 19) | Full-text finding |
|---|---|---|
| ReStraV | Closest prior art | Confirmed; also: no robustness tests at all, real/fake from different source datasets, and its threshold drifts badly across real domains (66% actual FPR in SPLIT's cross-real test). |
| D3 | Training-free, efficient | Confirmed; MobileNet-v3 keeps most of the signal (96.9 mAP on GenVideo), but near-zero recall at 0.1% FPR (SPLIT's evaluation). |
| NSG-VD | "Physics-driven" competitor | Heavy diffusion-score method (0.36 s on RTX 3090, needs a real reference bank); no robustness tests; high recall but ~86% accuracy. |
| SPLIT | Nearly our pipeline | **Stronger threat than doc 19 implied**: encoder-agnostic, training-free, best numbers at 0.1% FPR on ViF-Bench (2024-25 generators). |
| MotionPhys | Direct physics competitor | Moderate numbers (84.8 AUC), no latency, **camera motion ignored**. |
| HAAD | Physics trajectory statistic | **Single-image**; "trajectory" is a simulated latent rollout, not temporal. Threat downgraded. |
| DeFakeQ | Direct on-device prior art | Image-only; phone, SoC and runtime unnamed; 25-50 ms; no NPU details. Claim space "measured NPU video detector" stays open. |
| LADDER | Only stated CPU speed | Confirmed and richer: frame-rate confound, amplitude does not transfer but high-order/low-order ratio does, thresholds need real-only recalibration. |
| MG-RWKV | RWKV forensics | Localization on frozen features, in-domain only; RWKV-7 > Mamba (82.43 vs 80.15). Threat low. |
| EfficientIML | RWKV forensics | Image localization with a Vision-RWKV6 backbone; efficient but no device measurement. Threat low. |

---

## Part B. Short cards: rest of doc 19's top 30 (full text read; method, results and limitations sections)

### B1. "Physiological Signals as a Forensic Modality for Talking-Face Deepfake Detection" (PulseGuard; arXiv 2607.21776, Temple Univ.)
**Does.** RhythmFormer (UBFC checkpoint) extracts a 160-frame pulse waveform from a MediaPipe face crop; per-window z-score; 56-165 K-parameter 1-D classifiers. **Data.** Celeb-DF++ talking-face subset (7 generators), identity-disjoint split (41/9/9 celebrities). **Numbers.** AUC 0.806, EER 27.8% (Effort, a general detector, 0.830). Per generator 0.985 (Real3DPortrait) → 0.690 (IP-LAP), ranking stable across protocols; IP-LAP's rPPG looks "physiologically plausible". DeepFakesON-Phys reproduced: 0.999 → **0.622**. **Compute.** Not reported (classifier is tiny; RhythmFormer is the cost). **Limitations (stated).** Only 59 real identities; method labels assigned positionally; no skin-tone stratification; dual use. **Not tested.** Face swap, AI-generated video, compression, cross-dataset. **Vs us.** Shows the rPPG branch helps only for some generators and is near-useless for identity-preserving ones. **Threat: LOW** (supports a gated rPPG branch, does not pre-empt it).

### B2. "Complementary rPPG-Derived and Lip-Region Frequency Cues for Talking-Face Deepfake Detection" (arXiv 2609.22284, same group)
**Does.** RhythmFormer waveform + 64 lip-region DCT coefficients; concat, gated and cross-attention fusion. **Numbers.** In-domain: DCT 0.827, rPPG 0.824, **concat 0.891**. **Leave-one-generator-out: rPPG 0.752, DCT 0.729, concat 0.798**; each cue transfers to a different three held-out generators; IP-LAP near chance for both; an oracle per-generator choice would give 0.818. **Important caveat they state themselves:** real videos are 30 fps and fakes 24-25 fps, real videos contribute many windows and fakes one, and the RhythmFormer checkpoint was trained on 30 fps, so the "rPPG" signal may partly be a frame-rate/format confound; they explicitly **do not claim the signal is cardiac**. **Vs us.** Same frame-rate confound LADDER found. Any rPPG result of ours must control frame rate and windowing. **Threat: LOW** (it is evidence for careful evaluation, not a competitor).

### B3. "Beyond Ambiguous Visual Cues: Physiological Disruptions and Cross-Modal Inconsistencies in Deepfake Videos" (arXiv 2609.12668, Paris 8 / SJTU; MRAC '26)
**Does.** Builds face-swap (FaceFusion, SimSwap) and motion-transfer (Face-vid2vid) fakes **on top of rPPG datasets with contact-PPG ground truth** (COHFACE, UBFC-rPPG), so pulse disruption can be measured directly. Detector: bidirectional co-attention between PhysFormer rPPG tokens and OpenFace behaviour tokens (AUs, pose, gaze). **Numbers.** Ground truth: face swap keeps much of the pulse (PSD correlation 0.70 vs 0.82 real), motion transfer destroys it (0.34, negative SNR). Subject-disjoint 5-fold AUC: face swap **92.80** (rPPG alone 89.27, behaviour alone 51.16), motion transfer **96.78**. Celeb-DF-v2 after fine-tuning (not zero-shot): 86.08 AUC. **Limitations (stated).** Small controlled datasets (20/30 fps lab videos); no train-on-one/test-on-another; no compression, frame-rate, skin-tone tests; generated videos not released. **Vs us.** The cleanest evidence that rPPG carries signal for reenactment-type fakes, and that pairing it with motion/behaviour cues helps; but heavy extractors (PhysFormer, OpenFace) and lab data. **Threat: MEDIUM-LOW** (rPPG + motion fusion is published, but not on-device and not for AI-generated video).

### B4. "Hallucinated Heartbeats: Anomaly-Aware Remote Pulse Estimation" (arXiv 2303.06452, Notre Dame, 2023)
**Does.** Shows spatiotemporal rPPG networks output a realistic pulse (even a dicrotic notch) on videos with **no live person** (KITTI street scenes, noise on a still frame); proposes training with negative samples and spectral-flatness/entropy/std penalties plus an SVM anomaly detector on the waveform. **Numbers.** Two-class anomaly accuracy 73.7% (plain RPNet) → 75.8% (entropy penalty); hand-crafted CHROM/POS 52-62%. **Crucially, on DFDC deepfakes every method scores ≈48-50%, i.e. chance**: rPPG waveform statistics did not separate DFDC fakes from pulse-bearing video at all. Also: zero temporal padding in 3-D convs creates artificial frequencies. **Vs us.** A strong caution for the rPPG pillar: a learned rPPG estimator will happily output a plausible pulse for fakes; any rPPG feature must measure signal quality, not just heart rate. **Threat: LOW** (it is a risk to our method, not a competitor).

### B5. UMCL: "Unimodal-generated Multimodal Contrastive Learning for Cross-compression-rate Deepfake Detection" (arXiv 2511.18983, NTHU/NCKU/NYCU)
**Does.** From one video, derives three streams: rPPG (pre-trained on VIPL-HR, 160 frames, MTCNN faces), facial-landmark dynamics (LRNet encoder) and CLIP ViT-B/16 text-prompt embeddings; aligns them with affinity-matrix contrastive learning and a cross-quality loss that forces rPPG features to agree across compression levels. **Numbers.** FF++ cross-compression: train raw → test c23 95.69 AUC, → c40 80.21; train c23 → c40 80.57. FF++(c23) → Celeb-DF **87.02**, → DFD 94.74 AUC (CPML 86.00/93.46). Train FF++(c40) → Celeb-DF 84.22. Cross-manipulation weaker on NeuralTextures (90.41 vs Face X-ray 93.85). Robustness tests drop frames (hurts rPPG), perturb landmarks, and attack text prompts. **Compute.** Not reported in the sections read; three heavy encoders. **Limitations.** Texture-only manipulations (NT) are hard for rPPG+landmark cues. **Not tested.** AI-generated video, on-device cost. **Vs us.** The closest published "rPPG + motion/landmark dynamics + semantic" ensemble with compression robustness; ours differs by backbone (one RWKV encoder on NPU instead of three server encoders) and target (AI video). **Threat: MEDIUM** for the ensemble pillar on face deepfakes.

### B6. DeepFakesON-Phys (arXiv 2010.00400, UAM; AAAI-W 2021)
**Does.** DeepPhys-style convolutional attention network (motion branch on normalized frame differences, appearance branch for attention), initialised from a heart-rate model; only the final fully connected layers are trained. **Numbers.** Celeb-DF v2 **AUC 99.9**, DFDC Preview **98.2**, **frame-level, separate model per dataset (in-domain only)**, identity-disjoint splits; threshold "selected to maximize the accuracy in the evaluation". **Limitations (stated).** Illumination interference; future work on unseen manipulations. **Later evidence.** Reproduced at 0.622 AUC on Celeb-DF++ talking faces (B1); rPPG features at chance on DFDC in B4. **Vs us.** The historical anchor for "deepfakes lack a heartbeat"; its numbers are in-domain and should not be quoted as generalization. **Threat: LOW.**

### B7. VidAudit: "Auditing Generalization in AI-Generated Video Detection: A Six-Control Protocol and the VidAudit Toolkit" (arXiv 2606.31004, Indiana/HBKU)
**Does.** Defines six controls: (C1) canonical H.264 re-encode, (C2) leakage audit against a trivial baseline with fixed K = 12 non-I-frames, (C3) real-vs-real probe (dataset-identity floor), (C4) matched harness (same L2 logistic readout, split, LOGO), (C5) seeds + bootstrap CIs, (C6) cross-dataset. Surveys 20 papers: none applies all six; C3 appears in none. Adds **TemporalSpec**, 13 interpretable codec motion-vector features (spectral slope, flatness, ACF decay, acceleration kurtosis on a 4×4 cell grid), and **XSFF**, fusing it with ReStraV's 21-d DINOv2 trajectory. **Numbers (27k matched GenVidBench subset, audited LOGO OOD AUC / TPR at 0.1% FPR).** Three frame-count features: 0.998 unaudited → **0.529**. WaveRep 0.996 / 0.816; **ReStraV 0.931 / 0.634**; FVMD 0.880 / 0.027; RAFT-flow features 0.855 / 0.020; CLIP 0.852 / 0.238 but sits only +0.086 above its real-vs-real floor (carries dataset identity); TemporalSpec 0.832 / 0.024; **D3's XCLIP features under a common readout 0.557** (its native training-free head gives 0.887, so D3's power is in the head). XSFF 0.946. **On AIGVDBench (2025 generators) everything drops**: ReStraV 0.678 (0.195 on Open-Sora), TemporalSpec 0.602-0.687, fusion 0.694. **Compute.** TemporalSpec 14 ms/clip on one CPU core (after a canonical re-encode, ~2.5 s/clip if needed); RAFT ~400 ms/clip on an A40; WaveRep ~420 ms. **Limitations (stated).** Two benchmarks; several detectors not re-scored (ATSS, CMTA, DeMamba...); C3 cannot run on AIGVDBench (one real source); protocol can be gamed once known. **Vs us.** Defines the evaluation bar we must clear, shows codec motion vectors are a cheap CPU motion channel that complements DINOv2 trajectories, and shows trajectory detectors (ReStraV) are not robust to 2025 generators. Also introduces **WaveRep** (not in our doc-19 map) as the strongest audited detector. **Threat: MEDIUM** (a CPU motion + trajectory fusion now exists; mostly it is the yardstick).

### B8. GenVidBench (arXiv 2501.11340, Huawei Noah's Ark)
**Does.** 6.78 M videos; training pair (Pika, VideoCrafter2, ModelScope, T2V-Zero from VidProM prompts; real Vript) and test pair generated from the **same prompts/images** as the real test source (MuseV, SVD from HD-VG-130M frames; CogVideo, Mora from HD-VG-130M prompts; plus Sora, Kling), giving cross-source and cross-generator splits. **Numbers.** In-generator accuracy >97% (VideoSwin-T) but cross-generator as low as 54.7%; best cross-source/generator top-1 among 11 classifiers ≈ 80-85% (MViTv2 80.45, VideoSwin 80.39, DeMamba 85.47), with Sora recall near zero for several models. **Caveat (from its own Table 2 and VidAudit).** Sources differ in resolution (256² to 1920×1080) and frame rate (4-30 fps), which is the leak VidAudit's clip-length classifier exploits. **Vs us.** Required benchmark, but must be used with VidAudit-style controls (fixed frame count, canonical re-encode). **Threat: LOW** (resource).

### B9. AIGVDBench: "Your One-Stop Solution for AI-Generated Video Detection" (arXiv 2601.11035)
**Does.** 31 generators (20 open-source × 20k videos, 11 closed-source × 2k), 440k+ videos, faces excluded; **all videos re-encoded to H.264** to remove format bias; 33 detectors (video classifiers, image detectors, video detectors, VLMs), >1,500 evaluations, 8 analyses. **Findings relevant to us.** Higher-quality generators are *not* necessarily harder to detect; detectability mainly depends on how similar the test generator is to the training generator; VLMs show inconsistent judgements. Official cross-generator protocol: train on Open-Sora, test on all others (used by MotionPhys). **Vs us.** The 2025-generator benchmark where VidAudit shows trajectory detectors fall to ~0.68 AUC; a hard but necessary test. **Threat: LOW** (resource).

### B10. RWKVQuant (arXiv 2505.03803, Houmo AI / HIT; ICML 2025)
**Does.** Weight-only PTQ for RWKV-6, RWKV-7 **and Vision-RWKV**: per layer, choose scalar (GPTQ) or vector (GPTVQ) quantization using an entropy-based uniformity proxy plus a high-order-moment outlier proxy; codebook optimisation for RWKV's element-wise multiplications with percentile clipping of activations. **Key observations.** Smooth/rotation PTQ (SmoothQuant, QuaRot) cannot be fused through RWKV's token-shift, sigmoid and exp, adding runtime cost (QuaRot +99% FLOPs on RWKV-7); RWKV weights are more uniform than LLaMA's (~60% of layers suit scalar quantization vs ~10%). **Numbers.** **Vision-RWKV-Tiny (our backbone): ImageNet top-1 75.10 (FP16) → 70.41 at ~3.3 bits/weight** (GPTQ 69.74, GPTVQ 70.31); COCO box AP 41.70 → 40.22; ADE20K mIoU 43.3 → 41.70. VRWKV-S 80.10 → 78.74. Language: RWKV-6-14B <1% accuracy loss, 2.14× faster token generation and 2.83× less memory on an A6000. **Not tested.** Activation quantization (activations stay FP16), INT8/W8A16 integer kernels, NPUs, video. **Correction to doc 19:** doc 19 listed this as "language model, not vision"; the full text shows Vision-RWKV-T/S results. **Vs us.** Directly relevant evidence that VRWKV-T weights quantize well to ~3-4 bits, and that rotation-style tricks break on RWKV's non-linear ops; our open problem (doc 17) is activations and the WKV path on an NPU, which RWKVQuant does not address. **Threat: MEDIUM** for any "first quantized Vision-RWKV" claim (weights are done; integer activations on an NPU are not).

### B11. Quamba (arXiv 2410.13229, UT Austin / NYCU)
**Does.** Static 8-bit **per-tensor** weight-and-activation PTQ for selective SSMs (Mamba): clip/suppress the max of the SSM input x (most sensitive, because errors propagate through the linear recurrence) and quantize the SSM output y after a Hadamard transform (it carries massive outliers absent in attention outputs). **Numbers.** Mamba-2.8B W8A8: **1.72× lower generation latency on Nvidia Orin Nano 8G**, 1.2× on A5000, 0.9% average zero-shot accuracy drop; Jamba-52B ~1% drop. **Limitations (stated).** Accuracy drop "not negligible". Language only, GPU only. **Vs us.** The best published recipe for static INT8 on a linear recurrence, and its diagnosis (recurrence input sensitive, output has outliers) maps directly onto the WKV block in our graph. **Threat: LOW** (method source, different domain).

### B12. MambaQuant (arXiv 2501.13484, Houmo AI et al.; ICLR 2025)
**Does.** PTQ for Mamba family with KLT-enhanced rotation and smooth-fused rotation to equalise channel variance; static quantization for vision, dynamic for language. **Numbers (ImageNet, static).** **Vision Mamba-Tiny W8A8: RTN 37.4%, SmoothQuant 37.7%, QuaRot 59.3% vs FP16 76.1%; MambaQuant 75.6%** (W4A8 72.1%). Vim-S 80.5 → 80.3; Mamba-3d video (UCF-101) 89.6 → 89.0. Outliers sit in gate projections, output projections and the parallel-scan output, and the scan amplifies them. **Vs us.** The closest analogue to doc 17's W8A8 problem: a small recurrent vision backbone collapses under naive static W8A8 (−39 points) and needs variance-equalising transforms. **Threat: LOW** (supports our diagnosis; not RWKV, not NPU).

### B13. FEMBA on the Edge (arXiv 2603.26716, ETH/Bologna-style PULP work)
**Does.** Bidirectional Mamba EEG foundation model; quantization-aware training; deployment on a GAP9 RISC-V microcontroller with double-buffered weight streaming. **Numbers.** Naive **W8A8 PTQ collapses (AUROC 0.89 → 0.77, accuracy 81% → 55%)**; QAT recovers W8A8/W4A8 to within ~0.01 AUROC and enables W2A8. 1.70 s per 5 s window, 75 mJ, 44.1 mW, ~2 MB. They note SSM inference is memory-bound and needs **hardware support for the scan**, not just bandwidth reduction. **Vs us.** Third independent report that recurrent/SSM models break under naive INT8 PTQ, and that QAT fixes it; supports trying QAT if AI Hub PTQ cannot hold accuracy. **Threat: LOW.**

### B14. Aletheia / PhyLAA-X (arXiv 2604.16486, single independent author)
**Does.** Face-crop deepfake detector (60 MTCNN crops). Three physics maps (Farnebäck optical-flow curl, specular-highlight skewness, rPPG band power from forehead/cheek ROIs, 0.75-4 Hz) are injected into localized-artifact attention through cross-attention gating, plus a "resonance" gradient-alignment loss. Runs inside a 3-backbone ensemble (EfficientNet-B4+BiLSTM, ResNeXt-101+Transformer, Xception+Conv1D) with uncertainty-weighted fusion. **Numbers (AUC).** FF++ c23 0.992, Celeb-DF 0.981, DFDC 0.966, WildDeepfake 0.889, "avg cross" 0.951; c40 drop −2.4%; PGD-10 ε=0.02 accuracy 79.4%. Removing rPPG costs −4.1%, flow curl −3.9%, specular −2.7%. **Compute.** ONNX + TensorRT INT8, 510 ms end-to-end on a V100. **Limitations (stated).** Clips under 30 frames drop to AUC 0.89; <1 Mbps compression to 0.89; edge quantization is future work. **Caveats (ours).** A "stratified 70/15/15 split" across pooled datasets means the "cross-dataset" numbers are probably not leave-one-dataset-out; no baselines re-run beyond Xception/LAA-Net/DF40; some results rely on a commercial licensed corpus; single-author preprint. **Not tested.** AI-generated (non-face) video, phones/NPUs. **Vs us.** Same idea family (rPPG + flow + attention ensemble) for face deepfakes, server GPU. **Threat: LOW-MEDIUM** (overlaps our ensemble idea; weak evidence).

### B15. ATSS: Anomalous Temporal Self-Similarity (arXiv 2604.04029, XJTU/PolyU/UW)
**Does.** Captions every frame with BLIP-2 (8 frames), builds three T×T similarity matrices (visual, caption-text, visual-text cross-modal), encodes each with a Transformer and fuses them with bidirectional cross-attention. Idea: generated videos follow a prompt "anchor", so their frames are unnaturally self-similar. **Data.** Train on GenVideo train split (Pika fakes vs Youku-mPLUG reals); test on 40 generator subsets from GenVideo, EvalCrafter, VideoPhy, VidProM, with **MSR-VTT reals at test time**. **Numbers.** GenVideo mean AP 97.56 / AUC 97.11 (beats ReStraV AUC by 4.6, D3 AP by 5.4); VideoPhy AP 96.38; drops on **Sora (AUC 84.9)** and **StreamingT2V (AUC 76.2)**, whose refinement removes the repetitive self-similarity. **Compute.** Trained on one L40S; inference cost not reported (BLIP-2 flan-T5-XL captioning per frame is heavy). **Not tested.** Compression, frame-rate control, real-vs-real control (train and test reals come from different sources), cuts/camera motion, edge devices. **Vs us.** A second-order "trajectory" signal on frame similarity, but powered by a VLM; useless on a phone. Its Sora/ST2V failures show self-similarity cues fade as generators improve. **Threat: MEDIUM** (crowds "temporal-structure" claims; different compute class).

### B16. DeMamba / GenVideo (arXiv 2405.19707)
**Does.** Releases GenVideo (1.08 M fakes, 1.22 M reals from Kinetics-400 and Youku-mPLUG for training, MSR-VTT for test) and DeMamba, a plug-in Mamba module that splits CLIP/XCLIP patch tokens into 2×2 spatial zones and scans each zone continuously across time. **Numbers.** Many-to-many (train on many generators, test 10 subsets): DeMamba-XCLIP-FT recall 0.939 / F1 0.902 / AP 0.971 (XCLIP alone AP 0.715); Sora subset F1 0.65; adding Mamba costs ~4 M params on top of XCLIP-B (125 M params, 148 GFLOPs at 8×224²). 8 perturbations (H.264, JPEG, crop, watermark, noise, colour) reported as "best among models". **Not tested.** Edge deployment, frame-rate control, real-vs-real (train and test reals come from different sources). **Vs us.** The only published SSM/recurrent-family detector for AI video, but it is a 125 M server model on CLIP features; no quantization, no device. It is the nearest prior for "linear-recurrent backbone for AIGV detection". **Threat: MEDIUM** for the backbone pillar (a recurrent detector exists; an on-device one does not).

### B17. Efficient Temporally-Aware DeepFake Detection using H.264 Motion Vectors (arXiv 2311.10788, EPFL)
**Does.** Feeds H.264 motion vectors plus "information masks" (where MVs exist) from the decoder into a MobileNet two-stream classifier instead of RAFT optical flow. **Numbers (FF++, in-type accuracy).** MV+IM 74-84% vs RAFT-flow 61-68% per manipulation type; RGB+motion saturates at ~96% (RGB alone does as well, dataset too easy). Cross-forgery accuracy is low for all inputs (e.g. DF-trained MV+IM: 23-36% on other fake types). **Compute.** Turning MVs into input costs 0.1-1.3 MFLOPs per frame vs 0.14-1.9 TFLOPs for RAFT (480p-1080p). **Limitations (stated).** Face detection is still needed and dominates cost; dataset quality limits conclusions. **Not tested.** AI-generated video, re-encoded/transcoded inputs (MVs depend on the encoder), phones. **Vs us.** Shows codec MVs are a nearly free motion channel; VidAudit's TemporalSpec (B7) extends it to AIGV. A cheap complement to our trajectory features on device. **Threat: LOW.**

### B18. Celeb-DF++ (arXiv 2507.18015, OUC / Buffalo)
**Does.** Extends Celeb-DF (59 celebrities) with 22 recent forgery methods across face-swap (8), face-reenactment (7) and talking-face (7), and three protocols: GF-eval (train Celeb-DF face-swap, test all 22 methods), GFQ-eval (same, under c35/c45 compression), GFD-eval (train FF++ HQ, test each method). Re-evaluates 24 detectors. **Numbers.** Detectors drop ~5.2% frame-level / 7.1% video-level AUC vs Celeb-DF; GF-eval averages only ~72% AUC (best: Effort, 84.4% video-level, but weak across scenarios); compression costs another 2-7.5%. In GFD-eval, talking-face methods are the hardest column (most detectors 45-70% AUC). **Not tested.** Non-face AI video, rPPG/physiological detectors (B1 later did this on its talking-face split). **Vs us.** The current face benchmark with a talking-face split where trajectory and rPPG cues are least proven; required if we claim face-deepfake coverage. **Threat: LOW** (resource).

### B19. DeepfakeBench (arXiv 2307.01426, CUHK-SZ / Tencent / Buffalo; NeurIPS 2023 D&B)
**Does.** Unified preprocessing (frame extraction, face crop/align, masks, landmarks), 15 detectors, 9 datasets, frame-level AUC by default, train on FF++ c23 and test on 14 sets. **Findings.** Within-domain average AUC ~94-95% for the best (UCF, Xception, EfficientNet-B4, F3Net), but cross-domain much lower; "naive" backbones are as good as specialised methods in many settings; augmentations can hurt within-domain; pre-training and backbone choice matter as much as the method. **Not tested.** Temporal/video-level detectors (image-level only in v1), AI-generated video, compute. **Vs us.** The face-deepfake harness reviewers expect; its lesson (a plain backbone is a strong baseline) means our RWKV must be compared against a plain fine-tuned backbone of the same size, not only against published methods. **Threat: LOW** (resource).

### B20. Deepfake-Eval-2024 (arXiv 2503.02857, TrueMedia.org / UW / AI2)
**Does.** In-the-wild benchmark of media flagged by users in 2024: 45 h video, 56.5 h audio, 1,975 images, 88 websites, 52 languages; labelled by analysts (real-vs-fake disagreement <2.5%). Evaluates open-source detectors (off-the-shelf and fine-tuned on 60% of the data) and 22 anonymised commercial models. **Numbers.** Open-source AUC drops ~**50% for video** (45% image, 48% audio) relative to their original benchmarks; best commercial video model accuracy 0.78 / AUC 0.79; fine-tuned GenConViT approaches commercial. Diffusion-generated videos: −21.3% accuracy for off-the-shelf GenConViT/FTCN (gap 5.4% after fine-tuning); mixed real+fake faces −31%; non-facial manipulations −17.4%. Models that fail to run (no face found, length limits) simply have those files excluded. **Limitations (stated).** Small (evaluation-sized), costly labelling, label noise. **Vs us.** Strongest evidence that face-only, whole-clip assumptions fail in the wild and that non-face AI video is common; a realistic final test set for our system. **Threat: LOW** (resource; it motivates our scope).

### Part B summary (threat to our novelty)
| # | Paper | Threat | Why in one line |
|---|---|---|---|
| B1 | PulseGuard (rPPG talking-face) | MEDIUM | rPPG on talking faces done; 0.79 AUC cross-generator, server-side |
| B2 | rPPG + lip DCT | MEDIUM | shows frame-rate confound; rPPG+motion fusion exists |
| B3 | rPPG + behaviour co-attention | MEDIUM | multi-cue physiological ensemble exists (faces only) |
| B4 | Hallucinated Heartbeats | LOW (helps) | rPPG can be faked/hallucinated; raises our evaluation bar |
| B5 | UMCL | MEDIUM | rPPG + landmark + CLIP ensemble, compression-robust, faces |
| B6 | DeepFakesON-Phys | LOW | in-domain only; does not generalize |
| B7 | VidAudit | MEDIUM | MV + DINOv2 trajectory fusion exists; sets the eval bar |
| B8 | GenVidBench | LOW | benchmark (with fps/resolution leak) |
| B9 | AIGVDBench | LOW | benchmark; trajectory detectors fall to ~0.68 here |
| B10 | RWKVQuant | MEDIUM | VRWKV-T weights already quantized (~3.3 bpw, GPU, no activations) |
| B11 | Quamba | LOW | INT8 recipe for Mamba, language |
| B12 | MambaQuant | LOW | Vim-T W8A8 collapse and fix; supports our diagnosis |
| B13 | FEMBA | LOW | SSM PTQ collapse + QAT fix on MCU, EEG |
| B14 | Aletheia | LOW-MEDIUM | rPPG + flow + attention ensemble, weak evaluation |
| B15 | ATSS | MEDIUM | temporal self-similarity via VLM captions, heavy |
| B16 | DeMamba | MEDIUM | recurrent (Mamba) AIGV detector exists, server only |
| B17 | H.264 MVs | LOW | cheap codec motion channel; we can reuse |
| B18 | Celeb-DF++ | LOW | benchmark |
| B19 | DeepfakeBench | LOW | benchmark/harness |
| B20 | Deepfake-Eval-2024 | LOW | in-the-wild benchmark; motivates non-face scope |
