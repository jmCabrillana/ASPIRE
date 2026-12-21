"""WordLab: batched offline probe of the frozen SmolVLA with arbitrary LANGUAGE CONTEXTS (no simulator).
    W = WordLab(); i = W.add(obs)                      # image + state embeddings cached once per observation
    A = W.run([(i, "put the bowl on the plate"), ...], noise=(0,1))   # -> (n, 50, 7) unnormalised chunks, mean over flow seeds
    each item: (obs id, text or token-id list or (T,960) embeddings, optional dict(mem=[texts], ...))
Padding is masked exactly like the policy's own (checked against Lab.chunk)."""
from __future__ import annotations
import os, sys, math
import numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "library")]
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
from steer.rollout import Policy
LANG0 = 128

def feats(a):
    """(n,50,7) -> dict cm / units: d10 (3), d50 (3), rot10 (3), grip10, close step"""
    t = np.clip(a[..., :3], -1, 1) * .95
    return np.concatenate([t[:, :10].sum(1), t.sum(1), a[:, :10, 3:6].sum(1), a[:, :10, 6:7].mean(1), a[:, :, 6:7].mean(1)], 1)
FN = ["x10","y10","z10","x50","y50","z50","rx","ry","rz","g10","g50"]

class WordLab:
    def __init__(s, policy=None):
        s.p = policy or Policy(); s.pol = s.p.policy; s.M = s.pol.model; s.V = s.M.vlm_with_expert
        s.tok = s.V.processor.tokenizer; s.emb = s.V.get_vlm_model().text_model.get_input_embeddings()
        s.dev = next(s.pol.parameters()).device; s.O = []; s.pad = s.tok.pad_token_id
        for q in s.pol.parameters(): q.requires_grad_(False)
        z = torch.zeros(1, 7, device=s.dev)
        s.mean = s.p.post(z).squeeze(0).float().to(s.dev); s.std = s.p.post(z + 1).squeeze(0).float().to(s.dev) - s.mean
    @torch.no_grad()
    def add(s, obs):
        b = s.pol._prepare_batch(s.p.pre(s.p.batch(obs, "x")))
        im, _ = s.pol.prepare_images(b); st = s.pol.prepare_state(b)
        e = torch.cat([s.V.embed_image(i)[0] * 960 ** .5 for i in im]); s.O.append((e, s.M.state_proj(st)[0]))
        return len(s.O) - 1
    def ids(s, text): return s.tok(text if text.endswith("\n") else text + "\n")["input_ids"]
    @torch.no_grad()
    def lang(s, x):
        if torch.is_tensor(x): return x.to(s.dev)
        return s.emb(torch.tensor(s.ids(x) if isinstance(x, str) else list(x), device=s.dev)) * 960 ** .5
    def noise(s, seed):
        torch.manual_seed(seed); return s.M.sample_noise((1, 50, 32), s.dev)
    @torch.no_grad()
    def prefix(s, items):
        """-> embs, pad mask, language lengths"""
        L = [s.lang(it[1]) for it in items]; T = max(len(l) for l in L); n = len(items)
        d = s.O[0][0].dtype
        E = torch.zeros(n, LANG0 + T + 1, 960, device=s.dev, dtype=d); P = torch.ones(n, LANG0 + T + 1, dtype=torch.bool, device=s.dev)
        for k, (it, l) in enumerate(zip(items, L)):
            e, st = s.O[it[0]]; E[k, :LANG0] = e; E[k, LANG0:LANG0 + len(l)] = l.to(d); P[k, LANG0 + len(l):LANG0 + T] = False
            E[k, -1] = st
        return E, P, [len(l) for l in L]
    @torch.no_grad()
    def prefill(s, E, P):
        att = torch.zeros(P.shape, dtype=torch.bool, device=s.dev); att[:, -1] = True
        return s.V.forward(attention_mask=make_att_2d_masks(P, att), position_ids=torch.cumsum(P, 1) - 1, past_key_values=None,
                           inputs_embeds=[E, None], use_cache=True)
    @torch.no_grad()
    def flow(s, kv, P, seed, step_hook=None):
        x = s.noise(seed).expand(len(P), -1, -1).clone(); N = s.pol.config.num_steps; dt = -1. / N
        for k in range(N):
            t = torch.full((len(P),), 1 + k * dt, device=s.dev, dtype=torch.float32)
            v = s.M.denoise_step(P, kv, x, t)
            if step_hook: v = step_hook(k, x, v)
            x = x + dt * v
        return (x[..., :7].float() * s.std + s.mean).cpu().numpy()
    def run(s, items, noise=(0,), bs=48):
        out = []
        for a in range(0, len(items), bs):
            E, P, _ = s.prefix(items[a:a + bs]); _, kv = s.prefill(E, P)
            out.append(np.mean([s.flow(kv, P, n) for n in noise], 0))
        return np.concatenate(out)

def _mix(s, items, noise=(0,), bs=64):
    """items: (obs id, instruction, [contexts], weights (C, K)) -> list of (C, 50, 7): v = v(instr) + sum_k w_k (v(ctx_k) - v(instr))"""
    out = []
    for (i, T, ctx, w) in items:
        w = torch.tensor(np.atleast_2d(w), dtype=torch.float32, device=s.dev); C, K = w.shape
        E, P, _ = s.prefix([(i, t) for t in [T] + list(ctx)]); _, kv0 = s.prefill(E, P)
        import copy
        res = []
        for n in noise:
            kv = copy.deepcopy(kv0); [ (setattr(L, 'keys', L.keys.repeat(C, 1, 1, 1)), setattr(L, 'values', L.values.repeat(C, 1, 1, 1))) for L in kv.layers]
            PP = P.repeat(C, 1); x = s.noise(n).expand(C, -1, -1).clone(); N = s.pol.config.num_steps
            for k in range(N):
                t = torch.full((C * (K + 1),), 1 - k / N, device=s.dev); v = s.M.denoise_step(PP, kv, x.repeat_interleave(K + 1, 0), t).view(C, K + 1, 50, -1)
                x = x - (v[:, 0] + (w[:, :, None, None] * (v[:, 1:] - v[:, :1])).sum(1)) / N
            res.append((x[..., :7].float() * s.std + s.mean).cpu().numpy())
        out.append(np.mean(res, 0))
    return out
WordLab.mix = torch.no_grad()(_mix)
