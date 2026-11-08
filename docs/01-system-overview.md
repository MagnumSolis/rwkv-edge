# 1. System Overview

## The one-sentence idea

A real-time, zero-cloud AI that watches a video stream on a phone and flags
fake / manipulated content — running entirely on the phone's NPU, not the cloud.

## Why "edge"?

Cloud detection (upload the clip, get an answer) has three fatal flaws for a
product: **latency** (seconds), **privacy** (raw video leaves the device), and
**cost** (a GPU server per concurrent stream). An on-device detector inverts
all three: millisecond latency, nothing leaves the phone, and the marginal
cost per user is zero because the silicon is already in their pocket.

The catch: phone NPUs are ~10–100× less compute than a datacenter GPU and
float32 is expensive in both memory bandwidth and battery. That is why the
whole project is a quantization story as much as a model story.

## The two-model architecture

The system is two cooperating components:

1. **The sensor — Vision-RWKV (this semester, MLEE).** A visual backbone that
   maps each video frame to a compact semantic feature vector. It replaces the
   transformer's quadratic attention with a **linear recurrent scan**, so its
   cost grows linearly with image size — cheap enough for an NPU, and its
   recurrent form is unusually *stable under streaming* (it processes frames
   like a signal, not like independent snapshots).
2. **The physics engine — HOFAR (next semester, SOP).** A kinematics module
   that treats the sensor's feature stream as a dynamical system: each frame
   gives a *position*, differences between frames give *velocity*, and a
   learned acceleration field predicts what *should* happen next. Real
   footage obeys physics (momentum, inertia, gravity); most generative fakes
   violate it in the second derivative. An anomaly flag fires when the
   observed acceleration deviates beyond a threshold τ.

Why two models instead of one big one? The sensor is *appearance-based*
(what is in the frame); the physics engine is *behavioral* (how it moves).
Fakes that fool appearance models often still fail the kinematics test, and
vice versa — the pair is an adversarial moat. This is also why deepfake
detection is the right *academic* proving ground: Moving MNIST with explicit
physical dynamics gives clean, defensible evidence.

## Scope decisions (locked Oct 12)

- **Semester benchmark target: 16–25 ms/frame** on the OnePlus 15R's Hexagon
  v81 NPU (25 ms = concept-note contract at 40 fps equivalent; 16.6 ms = 60 fps
  stretch). "Under 5 ms" is a *product* aspiration, not this semester's goal.
- **Academic scope:** deepfake detection on Moving MNIST. The broader
  Edge-Vision SDK (ADAS, drones, wearables) is the product vision, not the
  deliverable.
- **Evidence over assumption:** quantization choices (which nodes stay in
  float) are driven by measured SQNR sensitivity, not intuition.

## Hardware pipeline status

The Qualcomm toolchain is already **proven on real silicon**: a hand-built
MatMul graph was compiled for the SM8845 (Snapdragon 8 Gen 5) and executed on
the phone's Hexagon v81 NPU with bit-identical output to the NumPy reference.
What remains is doing the same with the real VRWKV-Tiny model — that is what
this repo automates.

## How the roadmap maps to this repo

```
1_mlee_quantization/      Semester-1 sensor work
  export_onnx.py         VRWKV-Tiny → static ONNX (done, cosine 1.000000)
  bi_wkv_torch.py        pure-torch transcription of the CUDA Bi-WKV kernel
  mixed_precision_ptq.py naive full-INT8, then mixed-precision quantization
  sqnr_profile.py        layer-wise SQNR sensitivity ranking
2_qnn_hardware_deployment/
  generate_raw_tensors.py  frames → raw float32 input files for qnn-net-run
  compile_and_deploy.sh     ONNX → DLC → HTP context binary → device run
docs/                    this knowledge base
```

Artifacts (`.onnx`, `.pth`, context binaries) are gitignored by policy — they
are large binaries reproducible from source; the repo holds the *pipeline*,
not the products.
