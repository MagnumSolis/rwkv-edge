"""RRDBNet (Real-ESRGAN x4plus generator), minimal re-implementation for export.

Provenance and licences (keep this header with the file):
  * Architecture: ESRGAN / Real-ESRGAN "RRDBNet" by Xintao Wang et al. The reference
    implementation is basicsr/archs/rrdbnet_arch.py in BasicSR (Apache-2.0,
    https://github.com/XPixelGroup/BasicSR). This file re-implements the same module
    structure and parameter names from that description so that the published weights
    load with strict=True. It copies no BasicSR code verbatim.
  * Weights: RealESRGAN_x4plus.pth, release v0.1.0 of
    https://github.com/xinntao/Real-ESRGAN (BSD-3-Clause, Copyright (c) 2021 Xintao Wang).
    State dict key "params_ema". The weights are downloaded at run time and never committed.
  * Paper: Wang et al., "Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure
    Synthetic Data", ICCVW 2021 (arXiv:2107.10833).

Configuration for x4plus: num_in_ch 3, num_out_ch 3, num_feat 64, num_block 23,
num_grow_ch 32, scale 4 (two nearest x2 upsamples). Expected parameter count 16,697,987.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

X4PLUS_URL = ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"
              "RealESRGAN_x4plus.pth")
X4PLUS_PARAMS = 16_697_987


class ResidualDenseBlock(nn.Module):
    """Five 3x3 convs with dense connections, LeakyReLU(0.2); output = x5 * 0.2 + x."""

    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=False)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block: three RDBs, output = out * 0.2 + x."""

    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """conv_first -> 23 x RRDB -> conv_body (+skip) -> 2 x (nearest x2, conv, lrelu)
    -> conv_hr, lrelu -> conv_last. Scale 4 only (no pixel-unshuffle branch)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                 num_grow_ch=32, scale=4):
        super().__init__()
        assert scale == 4, "this re-implementation covers the x4 configuration only"
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=False)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


def load_x4plus(pth_path, key="params_ema"):
    """Gate E1: strict load of the published x4plus weights. Returns (model, report)."""
    ckpt = torch.load(pth_path, map_location="cpu", weights_only=True)
    if key not in ckpt:
        raise KeyError(f"{pth_path}: key {key!r} not found, keys = {list(ckpt)}")
    sd = ckpt[key]
    model = RRDBNet(3, 3, 64, 23, 32, 4)
    res = model.load_state_dict(sd, strict=True)  # raises on any mismatch
    n_params = sum(p.numel() for p in model.parameters())
    report = {"missing_keys": list(res.missing_keys), "unexpected_keys": list(res.unexpected_keys),
              "ckpt_tensors": len(sd), "params": n_params, "params_expected": X4PLUS_PARAMS}
    if n_params != X4PLUS_PARAMS:
        raise ValueError(f"param count {n_params} != expected {X4PLUS_PARAMS}")
    model.eval()
    return model, report
