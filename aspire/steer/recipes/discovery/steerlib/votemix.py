"""Spectral vote mixer (recipe R15). The action expert sums two remembered places in its cross-attention layers: one recalled by the
picture (agentview tokens) and one recalled by the sentence (instruction tokens + state token, which reads the instruction).
The sum is additive (2% interaction) and sits in DCT modes 0-2 along the 50 action tokens. This module splits each cross-attention
output exactly by source segment and rescales each segment's deviation from its mean mu:
    out += sum_seg (gain[seg]-1) * lowpass(P_seg - mu[phase, layer, flow step, seg])
    mix = VoteMixer(ctx, mu, gains=(0,1,2,2)); mix.phase = 0..6 (replan index at 10 steps) or None = off
mu: tools/a10_mu.py (frozen forward passes over trained start frames x trained instructions; no training)."""
from __future__ import annotations
import numpy as np, torch
SEGS = ("image", "image2", "lang", "state")


def dct_rows(K, n=50):
    return torch.tensor([[np.sqrt((1 if k == 0 else 2) / n) * np.cos(np.pi * (i + .5) * k / n) for i in range(n)]
                         for k in range(K)], dtype=torch.float32)


class VoteMixer:
    def __init__(self, ctx, mu, gains=(0., 1., 2., 2.), rotate=None):
        self.v = ctx.vla.model.vlm_with_expert
        dev = next(self.v.parameters()).device
        self.mu = torch.as_tensor(np.asarray(mu, dtype=np.float32)).to(dev)      # phase, cross layer, step, seg, K, 960
        self.M = dct_rows(self.mu.shape[-2]).to(dev)
        self.k = torch.tensor(gains, device=dev, dtype=torch.float32) - 1
        self.Q = None
        if rotate is not None:                                                   # control: same size, random direction
            g = torch.Generator().manual_seed(rotate); self.Q = torch.linalg.qr(torch.randn(960, 960, generator=g))[0].to(dev)
        self.phase, self.step, self.call, self.pre, self.size = None, 0, 0, True, 0.
        self._f, self._a = self.v.forward, self.v.eager_attention_forward
        ctx.patch(self.v, "forward", self.forward)
        ctx.patch(self.v, "eager_attention_forward", self.attention)

    def forward(self, **kw):
        self.pre = kw.get("past_key_values") is None
        if self.pre: self.step = 0
        self.call = 0
        r = self._f(**kw)
        if not self.pre: self.step += 1
        return r

    def attention(self, mask, B, hd, q, k, v):
        if self.pre: return self._a(mask, B, hd, q, k, v)
        l = self.call; self.call += 1
        out = self._a(mask, B, hd, q, k, v)
        if l % 2 == 0 or self.phase is None: return out                          # even layers: self-attention
        g = q.shape[2] // k.shape[2]
        w = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.repeat_interleave(g, 2).float()) * hd ** -.5
        w = w.masked_fill(~mask[:, None], torch.finfo(torch.float32).min).softmax(-1)
        vv, n = v.repeat_interleave(g, 2).float(), k.shape[1]
        P = torch.stack([torch.einsum("bhqk,bkhd->bqhd", w[..., a:b], vv[:, a:b]).reshape(B, q.shape[1], -1)
                         for a, b in ((0, 64), (64, 128), (128, n - 1), (n - 1, n))])
        c = torch.einsum("km,sbmd->bskd", self.M, P) - self.mu[self.phase, l // 2, self.step][None]
        e = torch.einsum("s,bskd->bkd", self.k, c)
        if self.Q is not None: e = e @ self.Q
        self.size = float(e.norm())
        return out + torch.einsum("km,bkd->bmd", self.M, e).to(out.dtype)
