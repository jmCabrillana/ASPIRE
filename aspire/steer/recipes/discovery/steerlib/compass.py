"""Sentence compass: steer the VLA with the plans its own sentences evoke. No gradient, no stored vector, no training.

The action expert's velocity is computed for the given instruction AND for K other sentences (own KV caches, same images, same state, same
noisy actions); the executed flow follows  v = v(instr) + sum_k w_k * (v(sentence_k) - v(instr)).  The instruction is never replaced: with
w = 0 this is the frozen VLA. The weights come from the VLA itself: J[k] = plan(sentence_k) - plan(instr) (one batched pass), then w = the ridge
solution of J^T w = wanted change of the next 10 steps, then a look-ahead over a few doses with the flow noise of the coming call.

    C = Compass(ctx, SENTENCES); C.seed = t
    info = C.command(obs, want, weight)      # want: {feature: value} over x y z (cm, next 10 steps) rx ry rz (rotation units); sets the weights
"""
from __future__ import annotations
import numpy as np, torch
LANG0 = 128
FEATS = ["x", "y", "z", "rx", "ry", "rz", "grip"]
PLACES = ["put the bowl on the stove", "put the bowl on top of the cabinet", "put the bowl on the plate", "put the wine bottle on the rack",
          "put the cream cheese in the bowl", "push the plate to the front of the stove", "open the middle drawer of the cabinet",
          "pick up the cream cheese and place it in the basket"]


def features(a):
    """(n, 50, 7) unnormalised chunks -> (n, 7): displacement (cm) and rotation (action units) over the next 10 steps, gripper"""
    return np.c_[np.clip(a[:, :10, :3], -1, 1).sum(1) * .95, a[:, :10, 3:6].sum(1), a[:, :10, 6].mean(1)]


class Compass:
    def __init__(self, ctx, sentences=PLACES, doses=(0.6, 1.0, 1.5), ridge=0.3, rounds=2, sign=1.0, shuffle=None):
        self.ctx, self.p = ctx, ctx.policy; self.m = m = ctx.vla.model.vlm_with_expert; self.M = ctx.vla.model
        self.orig = m.forward; self.S = list(sentences); self.K = len(self.S); tok = m.processor.tokenizer
        ids = [tok(s + "\n")["input_ids"] for s in self.S]; self.T = max(map(len, ids)); dev = self.dev = next(ctx.vla.parameters()).device
        emb = m.get_vlm_model().text_model.get_input_embeddings(); self.L = torch.zeros(self.K, self.T, 960, device=dev); self.pad = torch.zeros(self.K, self.T, dtype=torch.bool, device=dev)
        for k, i in enumerate(ids):
            self.L[k, :len(i)] = emb(torch.tensor(i, device=dev)).detach() * 960 ** .5; self.pad[k, :len(i)] = True
        self.w = None; self.seed = 0; self.doses, self.ridge, self.rounds, self.sign, self.shuffle = doses, ridge, rounds, sign, shuffle
        self.steps = range(5, 10)                                    # flow steps where the mix acts (they carry 93 % of the effect)
        if getattr(ctx, 'introspect', None) is not None: ctx.introspect.attention = False   # logging only; slow with side batches
        ctx.patch(m, "forward", self.forward); self.clock = 0
        oa, oc = m.forward_attn_layer, m.forward_cross_attn_layer
        ctx.patch(m, "forward_attn_layer", lambda ml, ie, li, pos, *a, **k: oa(ml, ie, li, self._pos(ie, pos, False), *a, **k))
        ctx.patch(m, "forward_cross_attn_layer", lambda ml, ie, li, pos, *a, **k: oc(ml, ie, li, self._pos(ie, pos, True), *a, **k))

    # ---- the plan clock: action token i reads its position as i + clock (steps 5-9), so the first executed steps are the plan's later part --
    def _pos(self, ie, pos, cross):
        if not self.clock or ie[0] is not None or not getattr(self, "late", False): return pos
        pos = pos.clone(); pos[:, 1 if cross else 0:] += self.clock          # cross layers re-zero the positions on the first token
        return pos

    # ---- the mix, inside the network -------------------------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None):
        kw = dict(use_cache=use_cache); self.late = past_key_values is not None and self.k >= 5
        out = self.orig(attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kw)
        if past_key_values is None:                                  # prefix: side caches of the K sentences
            self.k = 0; self.side = None
            if self.w is not None:
                from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
                E = inputs_embeds[0][:1]; K, T = self.K, self.T
                X = torch.cat([E[:, :LANG0].expand(K, -1, -1), self.L.to(E.dtype), E[:, -1:].expand(K, -1, -1)], 1)
                o = torch.ones(K, 1, dtype=torch.bool, device=self.dev); P = torch.cat([o.expand(-1, LANG0), self.pad, o], 1); a = torch.zeros_like(P); a[:, -1] = True
                _, kv = self.orig(attention_mask=make_att_2d_masks(P, a), position_ids=torch.cumsum(P, 1) - 1, past_key_values=None, inputs_embeds=[X, None], use_cache=True)
                B = len(inputs_embeds[0])
                for l in kv.layers: l.keys, l.values = l.keys.repeat(B, 1, 1, 1), l.values.repeat(B, 1, 1, 1)
                self.side, self.P = kv, P.repeat(B, 1)
            return out
        k, self.k = self.k, self.k + 1
        if self.side is None or (self.steps is not None and k not in self.steps): return out
        x = inputs_embeds[1]; B, n = x.shape[:2]; K = self.K; W = self.w if self.w.shape[0] == B else self.w[:1].expand(B, -1)
        am = torch.cat([self.P[:, None].expand(-1, n, -1), attention_mask[:, :, -n:].repeat_interleave(K, 0)], -1)
        pos = self.P.sum(1, keepdim=True) + torch.arange(n, device=self.dev)[None]
        o, _ = self.orig(attention_mask=am, position_ids=pos, past_key_values=self.side, inputs_embeds=[None, x.repeat_interleave(K, 0)], use_cache=use_cache)
        self.side.crop(self.P.shape[1])
        h0, h = out[0][1].float(), o[1].float().view(B, K, n, -1)       # the output head is linear: mixing here = mixing velocities
        self.last = h
        return [None, (h0 + (W[:, :, None, None] * (h - h0[:, None])).sum(1)).to(out[0][1].dtype)], out[1]

    # ---- choosing the weights --------------------------------------------------------------------------------------------
    @torch.no_grad()
    def look(self, obs, W):
        """features (len(W), 7) of the VLA's next 10 steps under weights W (n, K); W = one-hot k is sentence k's own plan"""
        W = np.atleast_2d(W); n = len(W); p = self.p
        b = p.policy._prepare_batch(p.pre(p.batch(obs, self.ctx.instruction)))
        b = {k: (v.expand(n, *v.shape[1:]) if torch.is_tensor(v) and v.ndim and v.shape[0] == 1 else v) for k, v in b.items()}
        keep = self.w; self.w = torch.tensor(W, dtype=torch.float32, device=self.dev)
        torch.manual_seed(self.seed); noise = self.M.sample_noise((1, 50, p.policy.config.max_action_dim), self.dev).expand(n, -1, -1).clone()
        a = p.policy._get_action_chunk(b, noise); self.w = keep
        return features(p.post(a.reshape(-1, a.shape[-1])).reshape(n, 50, -1).float().cpu().numpy())

    @torch.no_grad()
    def own_plans(self, obs):
        """features of the instruction's plan and of the K sentences' own plans (K + 1 rows)"""
        self.k1 = np.r_[np.zeros((1, self.K)), np.eye(self.K)]
        # one-hot mixing would cost (K+1)*K rows; run the sentences as an ordinary batch instead
        p = self.p; E, P, _ = [None] * 3
        n = self.K + 1; b = p.policy._prepare_batch(p.pre(p.batch(obs, self.ctx.instruction)))
        im, imk = self.ctx.vla.prepare_images(b); st = self.ctx.vla.prepare_state(b); tk = b["observation.language.tokens"]; mk = b["observation.language.attention_mask"].bool()
        keep = self.w; self.w = None
        E, P, A = self.M.embed_prefix(im, imk, tk, mk, state=st)
        T0 = E.shape[1] - LANG0 - 1; T = max(T0, self.T); L = torch.zeros(n, T, 960, device=self.dev, dtype=E.dtype); Q = torch.zeros(n, T, dtype=torch.bool, device=self.dev)
        L[0, :T0] = E[0, LANG0:-1]; Q[0, :T0] = P[0, LANG0:-1]; L[1:, :self.T] = self.L.to(E.dtype); Q[1:, :self.T] = self.pad
        X = torch.cat([E[:, :LANG0].expand(n, -1, -1), L, E[:, -1:].expand(n, -1, -1)], 1); o = torch.ones(n, 1, dtype=torch.bool, device=self.dev); P = torch.cat([o.expand(-1, LANG0), Q, o], 1)
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        a = torch.zeros_like(P); a[:, -1] = True
        _, kv = self.orig(attention_mask=make_att_2d_masks(P, a), position_ids=torch.cumsum(P, 1) - 1, past_key_values=None, inputs_embeds=[X, None], use_cache=True)
        torch.manual_seed(self.seed); x = self.M.sample_noise((1, 50, p.policy.config.max_action_dim), self.dev).expand(n, -1, -1).clone(); N = p.policy.config.num_steps
        self.k = 0; self.side = None
        for k in range(N): x = x - self.M.denoise_step(P, kv, x, torch.full((n,), 1 - k / N, device=self.dev, dtype=torch.float32)) / N
        self.w = keep; x = x[..., :7]
        return features(p.post(x.reshape(-1, 7)).reshape(n, 50, 7).float().cpu().numpy())

    def command(self, obs, want: dict, weight: dict | None = None, wmax=8.0):
        """want: absolute targets of the named features; other features keep the instruction's own plan (soft). Returns a log dict."""
        F = self.own_plans(obs); f0 = F[0]; J = (F[1:] - f0).T                                     # 7 x K
        s = np.array([1, 1, 1, 2.0, 2.0, 2.0, 2.0]) * np.array([1, 1, .5, .3, .3, .5, 1.0])         # default: hold what is not named, loosely
        tgt = f0.copy()
        for n, v in want.items(): i = FEATS.index(n); tgt[i] = v; s[i] = dict(x=1, y=1, z=1, rx=2, ry=2, rz=2, grip=2)[n]
        for n, v in (weight or {}).items(): s[FEATS.index(n)] = v
        cost = lambda f: float(np.sqrt((((f - tgt) * s) ** 2).sum()))
        A = J * s[:, None]; solve = lambda r: A.T @ np.linalg.solve(A @ A.T + self.ridge * np.eye(7), r * s)
        w, f = np.zeros(self.K), f0
        for r in range(self.rounds):
            if r and cost(f) < 0.7: break                              # good enough: save the second look-ahead
            d = solve(tgt - f); C = np.array([w + a * d for a in self.doses]); n1 = np.abs(C).sum(1, keepdims=True); C = C * np.minimum(1, wmax / np.maximum(n1, 1e-6))
            G = self.look(obs, C); i = int(np.argmin([cost(g) for g in G]))
            if cost(G[i]) >= cost(f): break
            w, f = C[i], G[i]
        w = self.sign * w
        if self.shuffle is not None: w = w[self.shuffle]                                               # control: the same weights on the wrong sentences
        self.w = torch.tensor(w, dtype=torch.float32, device=self.dev)[None] if np.abs(w).sum() > 1e-6 else None
        torch.manual_seed(self.seed)
        return dict(want=tgt, nat=f0, got=f, w=w)
