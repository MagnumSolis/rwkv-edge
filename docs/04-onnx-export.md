# 4. ONNX Export

## Why export at all?

PyTorch models are Python programs: dynamic shapes, control flow, arbitrary
library calls. Edge hardware compilers (Qualcomm QNN included) consume a
**static computation graph**: a fixed list of tensor operations (MatMul,
Conv, Exp, …) with fixed shapes and weights baked in. ONNX is the standard
serialization for that graph. The export step is the translation from
"research code" to "hardware description of the same math".

Our export is *static* on purpose: input fixed at `1×3×224×224`, all WKV loops
unrolled to primitives. The result is large (~30k ops, mostly the unrolled
Bi-WKV) but perfectly static — no loop constructs, no dynamic shapes.

## What the model actually is (repo audit)

The internet often claims a `rwkv_img` / timm model exists. **It does not.**
The real model is `class VRWKV` in
`classification/mmcls_custom/models/backbones/vrwkv.py` of
[OpenGVLab/Vision-RWKV](https://github.com/OpenGVLab/Vision-RWKV), with
config `vrwkv_tiny_8xb128_in1k.py`: `img_size=224, patch_size=16,
embed_dims=192, depth=12`. Weights come from a manual HuggingFace download
(`vrwkv_t_in1k_224.pth`) — there is no timm registry.

## The three obstacles and how export_onnx.py solves them

**1. Legacy framework imports.** vrwkv.py imports `mmcv` / `mmcls` APIs that
no longer exist in current releases. Installing them is a dependency swamp;
instead `load_vrwkv()` injects minimal **in-process shims** into
`sys.modules` before spec-loading the file: a `BaseModule`/`BaseBackbone`
that behave like `nn.Module`, a `PatchEmbed` shim whose `projection` is the
real `Conv2d(3, 192, kernel=16, stride=16)`, a `BACKBONES` registry whose
`register_module` is a no-op, `DropPath` spec-loaded from the repo itself
(via env var `VRWKV_DROP_PATH`), and `resize_pos_embed` as identity. The
shims provide *just enough surface* for vrwkv.py's definitions to execute.

**2. The hard CUDA import.** The module imports `bi_wkv_forward` from a CUDA
extension **at import time** — on a CPU machine that crashes. The shim for
`torch.utils.cpp_extension.load` returns a fake module, and we then patch
`RUN_CUDA` to the pure-torch function from `bi_wkv_torch.py` (doc 3). The
model never knows CUDA existed.

**3. Checkpoint format.** The HF checkpoint keys are prefixed `backbone.` —
stripped on load, `strict=False` (the head weights are discarded anyway:
we set `head = nn.Identity()` since the sensor output is the *feature map*,
not ImageNet class logits).

## The toolchain reality

`torch.onnx.export` in torch 2.14 uses the **dynamo** exporter. Two facts
learned the hard way:

- The dynamo path cannot emit opset 17 for our graph (no down-conversion
  adapter for `Pad`) — the model stays at **opset 18**. Per the session log
  this is benign for the SDK checker; confirm during QNN conversion.
- The export is slow (~15 min): the graph optimization pass over ~30k nodes
  dominates. Run it in the background with `-u` (unbuffered) and watch the log.

## The verification gate

Export correctness is *not* assumed — it is measured:

```
[verify] shape=(1, 192, 14, 14)  cosine=1.000000  max_abs_err=2.96e-05
```

A random 224×224 input goes through both the live torch model and the
exported ONNX in onnxruntime; the cosine similarity of the two feature maps
must be **≥ 0.9999**. This catches: shim mistakes (wrong PatchEmbed, wrong
pos-embed), transcription bugs in the WKV (would tank cosine fast), and
exporter numerical drift. It passed at cosine 1.000000.

Note the output shape: `(1, 192, 14, 14)` — 196 spatial positions × 192
channels, i.e. the per-patch feature map *before* pooling. That is the sensor
output HOFAR will consume.

## Practical notes

- The exported model is 34.9 MB ONNX + 105 MB `.onnx.data` (external
  tensors). **The two files must travel together** — QNN conversion reads both.
- Artifacts are gitignored; the pipeline (not the products) is the repo.
- Full command:

```
python export_onnx.py --vrwkv_repo <clone> --ckpt vrwkv_t_in1k_224.pth --out vrwkv_tiny.onnx
```
