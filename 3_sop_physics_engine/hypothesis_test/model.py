"""Next-frame predictor (doc 18 §4): conv encoder -> ConvGRU at 8x8 -> deconv decoder, ~105k params.

forward(x) is causal: the logits for frame t+1 depend only on frames 0..t.
"""
import torch
import torch.nn as nn

import config as C


class ConvGRUCell(nn.Module):
    def __init__(self, cin, hid):
        super().__init__()
        self.gates = nn.Conv2d(cin + hid, 2 * hid, 3, padding=1)
        self.cand = nn.Conv2d(cin + hid, hid, 3, padding=1)

    def forward(self, x, h):
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], 1)))
        return (1 - z) * h + z * n


class Predictor(nn.Module):
    def __init__(self, ch=C.ENC_CH, hid=C.HID):
        super().__init__()
        c1, c2 = ch
        self.hid = hid
        self.enc = nn.Sequential(
            nn.Conv2d(1, c1, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(c1, c2, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(c2, hid, 4, 2, 1), nn.ReLU())          # 64x64 -> 8x8
        self.cell = ConvGRUCell(hid, hid)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(hid, c2, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(c2, c1, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(c1, 1, 4, 2, 1))              # 8x8 -> 64x64 logits

    def forward(self, x):
        """x: (B, T, 1, 64, 64) in [0, 1]. Returns logits for frames 1..T-1 (B, T-1, 1, 64, 64)
        and encoder latents of the observed frames z (B, T, D)."""
        b, t = x.shape[:2]
        z = self.enc(x.reshape(b * t, 1, C.H, C.W)).reshape(b, t, self.hid, 8, 8)
        h = torch.zeros(b, self.hid, 8, 8)
        hs = []
        for i in range(t - 1):
            h = self.cell(z[:, i], h)
            hs.append(h)
        hs = torch.stack(hs, 1).reshape(b * (t - 1), self.hid, 8, 8)
        logits = self.dec(hs).reshape(b, t - 1, 1, C.H, C.W)
        return logits, z.reshape(b, t, -1)
