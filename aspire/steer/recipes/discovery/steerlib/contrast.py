"""Self-contrast guidance: velocity = sum_k W[k] * v(view_k), sum W = 1. A view is the SAME input with some of the model's own prefix tokens
hidden (words, image patches, state). No other text, no foreign activation. Mixing the expert's last hidden state mixes velocities exactly
(the output projection is linear). look(): the chunks for many weight vectors under the coming flow noise, one VLM pass per view.

    C = Contrast(ctx); C.views = [view, ...]; C.W = np.array([...])     # used by the next act()
    view = {"hide": [language positions], "phide": [absolute prefix positions]}      (hide closes the position gap, phide does not)
    P = C.look(obs, Ws)       # (N, 50, 7) unnormalised chunks;  C.seed fixes the noise of look() and act()
"""
from __future__ import annotations
import copy
import numpy as np, torch
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
LANG0 = 128

class Contrast:
    def __init__(self, ctx, seed=0):
        self.ctx, self.m = ctx, ctx.vla.model.vlm_with_expert
        self.orig, self.views, self.W, self.seed = self.m.forward, [{}], np.array([1.0]), seed
        ctx.patch(self.m, "forward", self.forward)

    @staticmethod
    def _off(view):
        lang = [LANG0 + h for h in (view.get("hide") or [])]
        return lang, lang + list(view.get("phide") or [])

    def _prefill(self, mask, pos, embs, view):
        lang, off = self._off(view); mask, pos = mask.clone(), pos.clone()
        if off: mask[:, off, :] = False; mask[:, :, off] = False
        if lang:
            gap = torch.zeros(mask.shape[-1], dtype=torch.long, device=pos.device); gap[lang] = 1
            pos = (pos - torch.cumsum(gap, 0)[None]).clamp(min=0)
        return self.orig(attention_mask=mask, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None], use_cache=True)

    def _expert(self, mask, pos, kv, embs, view):
        lang, off = self._off(view)
        if off: mask = mask.clone(); mask[:, :, off] = False
        return self.orig(attention_mask=mask, position_ids=pos - len(lang), past_key_values=kv, inputs_embeds=embs, use_cache=True)

    def forward(self, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None):
        if past_key_values is None:
            keep = [k for k in range(len(self.views)) if abs(self.W[k]) > 1e-6]
            self.cur = [(self.views[k], float(self.W[k])) for k in keep]; self.kvs = []; out0 = None
            for v, _ in self.cur:
                out, kv = self._prefill(attention_mask, position_ids, inputs_embeds[0], v); self.kvs.append(kv); out0 = out0 or out
            return out0, self.kvs[0]
        a = 0
        for i, (v, w) in enumerate(self.cur):
            kv = past_key_values if i == 0 else copy.deepcopy(self.kvs[i])
            (pre, h), k = self._expert(attention_mask, position_ids, kv, inputs_embeds, v); a = a + w * h
            if i == 0: k0 = k
        return [pre, a], k0

    @torch.no_grad()
    def look(self, obs, Ws):
        p = self.ctx.policy; M = p.policy.model; Ws = torch.as_tensor(np.asarray(Ws), dtype=torch.float32, device="cuda")
        b = p.policy._prepare_batch(p.pre(p.batch(obs, self.ctx.instruction)))
        imgs, im = p.policy.prepare_images(b); st = p.policy.prepare_state(b)
        e, pad, att = M.embed_prefix(imgs, im, b["observation.language.tokens"], b["observation.language.attention_mask"], state=st)
        m2 = make_att_2d_masks(pad, att); pos = torch.cumsum(pad, dim=1) - 1
        N, K, L = len(Ws), len(self.views), pad.shape[1]
        kvs = [self._prefill(m2, pos, e, v)[1] for v in self.views]
        big = copy.deepcopy(kvs[0])                                   # rows: view k, candidate n
        for l in range(len(big.layers)):
            for a in ("keys", "values"):
                setattr(big.layers[l], a, torch.cat([getattr(kv.layers[l], a).expand(N, -1, -1, -1) for kv in kvs], 0))
        pm = pad[:, None, :].expand(N * K, 50, L).clone(); off0 = pad.sum(-1)[:, None].expand(N * K, 1).clone()
        for k, v in enumerate(self.views):
            lang, off = self._off(v)
            if off: pm[k * N:(k + 1) * N, :, off] = False
            off0[k * N:(k + 1) * N] -= len(lang)
        torch.manual_seed(self.seed); T = p.policy.config.num_steps
        x = M.sample_noise((1, 50, p.policy.config.max_action_dim), "cuda").expand(N, -1, -1).clone()
        for s in range(T):
            t = torch.tensor(1.0 - s / T, dtype=torch.float32, device="cuda").expand(N)
            se, sp, sa = M.embed_suffix(x, t); mask = torch.cat([pm, make_att_2d_masks(sp, sa).repeat(K, 1, 1)], 2)
            ps = off0 + torch.cumsum(sp, 1).repeat(K, 1) - 1
            (_, h), _ = self.orig(attention_mask=mask, position_ids=ps, past_key_values=big, inputs_embeds=[None, se.repeat(K, 1, 1)], use_cache=True)
            big.crop(L)
            h = (h.reshape(K, N, *h.shape[1:]) * Ws.T[:, :, None, None].to(h.dtype)).sum(0)[:, -50:]
            x = x - M.action_out_proj(h.float()) / T
        a = x[:, :, :p.policy.config.action_feature.shape[0]]
        out = p.post(a.reshape(-1, a.shape[-1])).reshape(N, 50, -1).float().cpu().numpy()
        torch.manual_seed(self.seed)
        return out
