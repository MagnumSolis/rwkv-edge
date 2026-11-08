#!/usr/bin/env python3
"""Pure-torch transcription of Vision-RWKV's Bi-WKV CUDA kernel.

Source of truth (both are mathematically identical):
  classification/mmcls_custom/models/backbones/cuda/wkv_cuda.cu        (2024)
  classification/mmcls_custom/models/backbones/cuda_new/bi_wkv_kernel.cu (2025)

Why this exists: the upstream model calls a compiled CUDA extension
(wkv_cuda.bi_wkv_forward) via RUN_CUDA. This host has no NVIDIA GPU, and a
custom .cu op cannot be traced by torch.onnx.export anyway. The transcription
below reproduces the kernel exactly, including:
  - TOKEN_SPLIT = 32 token chunks, _T = ceil(T/32) tokens per chunk
  - log-space (max-stabilized) scans in both directions
  - the cross-chunk merge passes (shfl loops 2 and 3)
  - the self-subtraction of the chunk's first token from the forward state
  - the (i+1) % T wraparound in the output-loop forward update

All exp() arguments are <= 0 by construction of the max-stabilization, except
the self-subtraction for empty chunks (clamped, exact for valid chunks).

Optional cross-validation on a CUDA machine (e.g. RTX 4050, sm_86):
  python validate_wkv_cuda.py
"""
import torch

MIN_VALUE = -1e38
EPS = 1e-6
TOKEN_SPLIT = 32


def _chunk_gather(kc, idx_t):
    """kc: (B, TS, TT, C); idx_t: list[TS] of local token indices -> (TS, B, C)."""
    B, TS, TT, C = kc.shape
    idx = torch.tensor(idx_t, dtype=torch.long, device=kc.device)
    g = kc.gather(2, idx.view(1, TS, 1, 1).expand(B, TS, 1, C)).squeeze(2)  # (B, TS, C)
    return g.permute(1, 0, 2)


def _seq_gather(k, idx_t):
    """k: (B, T, C); idx_t: list[TS] of global token indices -> (TS, B, C)."""
    B, T, C = k.shape
    idx = torch.tensor(idx_t, dtype=torch.long, device=k.device).clamp(0, T - 1)
    g = k.gather(1, idx.view(1, -1, 1).expand(B, -1, C))  # (B, TS, C)
    return g.permute(1, 0, 2)


def bi_wkv_forward(w, u, k, v):
    """Transcription of bi_wkv_cuda_forward_kernel.

    w, u: (C,) decay and bonus (caller already divided spatial_decay / T).
    k, v: (B, T, C) float32. Returns y: (B, T, C).
    """
    B, T, C = k.shape
    TS = TOKEN_SPLIT
    TT = (T + TS - 1) // TS  # _T in the kernel
    Tpad = TS * TT
    dev = k.device

    if Tpad > T:
        kp = torch.nn.functional.pad(k, (0, 0, 0, Tpad - T))
        vp = torch.nn.functional.pad(v, (0, 0, 0, Tpad - T))
    else:
        kp, vp = k, v
    kc = kp.reshape(B, TS, TT, C)
    vc = vp.reshape(B, TS, TT, C)

    starts = [t * TT for t in range(TS)]
    lengths = [max(0, min(T - t * TT, TT)) for t in range(TS)]

    zeros = lambda: torch.zeros(TS, B, C, device=dev)
    mins = lambda: torch.full((TS, B, C), MIN_VALUE, device=dev)

    # ---- loop 1: per-chunk forward and reverse scans (batched over chunks) ----
    c1, d1, o1_1 = zeros(), zeros(), mins()  # forward scan state
    a1, b1, o2_1 = zeros(), zeros(), mins()  # reverse scan state
    for l in range(TT):
        m = torch.tensor([l < L for L in lengths], device=dev).view(TS, 1, 1)

        # forward: token at local l, decay w*l
        kk = kc[:, :, l].permute(1, 0, 2)
        vv = vc[:, :, l].permute(1, 0, 2)
        no = torch.maximum(o1_1, kk - w * l)
        e1 = torch.exp(o1_1 - no)
        e3 = torch.exp(kk - w * l - no)
        c1 = torch.where(m, e1 * c1 + e3 * vv, c1)
        d1 = torch.where(m, e1 * d1 + e3, d1)
        o1_1 = torch.where(m, no, o1_1)

        # reverse: mirror token (local lengths-1-l), decay w*(l+1)
        idx_r = [max(0, L - 1 - l) if L > 0 else 0 for L in lengths]
        kk_r = _chunk_gather(kc, idx_r)
        vv_r = _chunk_gather(vc, idx_r)
        no = torch.maximum(o2_1, kk_r - w * (l + 1))
        e2 = torch.exp(o2_1 - no)
        e3 = torch.exp(kk_r - w * (l + 1) - no)
        a1 = torch.where(m, e2 * a1 + e3 * vv_r, a1)
        b1 = torch.where(m, e2 * b1 + e3, b1)
        o2_1 = torch.where(m, no, o2_1)

    # ---- loop 2: merge reverse states of chunks i < t into thread t ----
    a2, b2, o4 = zeros(), zeros(), mins()
    for i in range(TS):
        m = torch.tensor([t > i for t in range(TS)], device=dev).view(TS, 1, 1)
        exp_w = torch.tensor([float((t - i - 1) * TT) for t in range(TS)],
                             device=dev).view(TS, 1, 1)
        ai = a1[i].unsqueeze(0)
        bi = b1[i].unsqueeze(0)
        o2i = o2_1[i].unsqueeze(0)
        no = torch.maximum(o2i - w * exp_w, o4)
        a2 = torch.where(m, a2 * torch.exp(o4 - no) + ai * torch.exp(o2i - w * exp_w - no), a2)
        b2 = torch.where(m, b2 * torch.exp(o4 - no) + bi * torch.exp(o2i - w * exp_w - no), b2)
        o4 = torch.where(m, no, o4)
    a, b, o2 = a2, b2, o4  # kernel: a = a2; b = b2; o2 = o4

    # ---- loop 3: merge forward states of chunks i >= t into thread t ----
    c2, d2, o3 = zeros(), zeros(), mins()
    for i in range(TS):
        m = torch.tensor([t <= i for t in range(TS)], device=dev).view(TS, 1, 1)
        exp_w = torch.tensor([float((i - t) * TT) for t in range(TS)],
                             device=dev).view(TS, 1, 1)
        ci = c1[i].unsqueeze(0)
        di = d1[i].unsqueeze(0)
        o1i = o1_1[i].unsqueeze(0)
        no = torch.maximum(o1i - w * exp_w, o3)
        c2 = torch.where(m, c2 * torch.exp(o3 - no) + ci * torch.exp(o1i - w * exp_w - no), c2)
        d2 = torch.where(m, d2 * torch.exp(o3 - no) + di * torch.exp(o1i - w * exp_w - no), d2)
        o3 = torch.where(m, no, o3)

    # ---- self-subtraction of chunk's first token from the forward state ----
    # clamp is a no-op for valid chunks (k[start] <= o3 by definition of max);
    # it only prevents inf*0=NaN for empty chunks where o3 = MIN_VALUE.
    kk_sub = kc[:, :, 0].permute(1, 0, 2)
    vv_sub = vc[:, :, 0].permute(1, 0, 2)
    e_sub = torch.exp(torch.clamp(kk_sub - o3, max=80.0))
    c = c2 - e_sub * vv_sub
    d = d2 - e_sub
    o1 = o3

    # ---- output loop (batched over chunks) ----
    y_steps = []
    for l in range(TT):
        m = torch.tensor([l < L for L in lengths], device=dev).view(TS, 1, 1)
        kk = kc[:, :, l].permute(1, 0, 2)
        vv = vc[:, :, l].permute(1, 0, 2)

        no = torch.maximum(o1, u + kk)
        no = torch.maximum(no, o2)
        e1 = torch.exp(o1 - no)
        e2 = torch.exp(o2 - no)
        e3 = torch.exp(u + kk - no)
        yy = (c * e1 + a * e2 + e3 * vv) / (d * e1 + b * e2 + e3 + EPS)
        y_steps.append(torch.where(m, yy, torch.zeros_like(yy)).permute(1, 0, 2))  # (B, TS, C)

        # reverse update: decay old state by w, add current token (decay 0)
        no2 = torch.maximum(o2 - w, kk)
        e2u = torch.exp(o2 - w - no2)
        e3u = torch.exp(kk - no2)
        a = torch.where(m, e2u * a + e3u * vv, a)
        b = torch.where(m, e2u * b + e3u, b)
        o2 = torch.where(m, no2, o2)

        # forward update: anchor advances, remove token (i+1) % T
        idx2 = [((s + l + 1) % T) if (s + l) < T else 0 for s in starts]
        kk2 = _seq_gather(k, idx2)
        vv2 = _seq_gather(v, idx2)
        no1 = torch.maximum(o1 + w, kk2 + w)
        e1u = torch.exp(o1 + w - no1)
        e3u2 = torch.exp(kk2 + w - no1)
        c = torch.where(m, e1u * c - e3u2 * vv2, c)
        d = torch.where(m, e1u * d - e3u2, d)
        o1 = torch.where(m, no1, o1)

    y = torch.stack(y_steps, dim=2)  # (B, TS, TT, C)
    y = y.reshape(B, Tpad, C)[:, :T]
    return y


def RUN_WKV(w, u, k, v):
    """Drop-in replacement for the module-level RUN_CUDA in upstream vrwkv.py."""
    return bi_wkv_forward(
        w.detach().float().contiguous(),
        u.detach().float().contiguous(),
        k.detach().float().contiguous(),
        v.detach().float().contiguous(),
    )
