"""Language contexts as extra inputs of the ACTION EXPERT; the instruction, its tokens and its cache stay untouched.

WordMix(vlm_with_expert).install(ctx or None); .spec = None or dict(
    ctx   = [context, ...]        each a text's token ids or (T, 960) embeddings: prefilled in place of the instruction (own KV cache)
    w     = [weights]             velocity mixing: out = out(instr) + sum_i w_i * out(ctx_i). Exact in velocity space, because the
                                  output head is linear. Use weights that sum to 0 for a contrast (guidance along a concept).
    steps = iterable or None      flow steps (0..9) where the mix acts (None = all)
    mem   = [context, ...], gain  the context's word KV appended as extra memory next to the instruction (attention log-gain `gain`)
    layers= iterable or None      expert layers that see the memory
)"""
from __future__ import annotations
import torch
LANG0 = 128


class WordMix:
    def __init__(self, m):
        self.m, self.orig = m, m.forward
        self.o_attn, self.o_cross, self.o_eager = m.forward_attn_layer, m.forward_cross_attn_layer, m.eager_attention_forward
        self.spec, self.cur, self.M = None, None, None
        self.emb = m.get_vlm_model().text_model.get_input_embeddings(); self.last = None

    def install(self, ctx=None):
        put = (lambda n, f: ctx.patch(self.m, n, f)) if ctx is not None else (lambda n, f: setattr(self.m, n, f))
        put("forward", self.forward); put("forward_attn_layer", self._attn); put("forward_cross_attn_layer", self._cross)
        put("eager_attention_forward", self._eager)
        return self

    # --- memory: extra KV columns in the expert's attention -------------------------------------------------------------
    def _attn(self, ml, ie, li, *a, **k):
        self.where = ("self", li, ie[0] is None); return self.o_attn(ml, ie, li, *a, **k)

    def _cross(self, ml, ie, li, *a, **k):
        self.where = ("cross", li, True); return self.o_cross(ml, ie, li, *a, **k)

    def _eager(self, mask, B, hd, q, k, v):
        kind, li, den = self.where; M = self.M
        if not den or M is None or not self.active or (M["layers"] is not None and li not in M["layers"]):
            return self.o_eager(mask, B, hd, q, k, v)
        mk, mv = M["kv"][li]                                             # (1, T, heads, hd)
        if kind == "cross":
            e = self.m.lm_expert.layers[li].self_attn; f = lambda pr, x: pr(x.reshape(*x.shape[:2], -1).to(pr.weight.dtype)).view(*x.shape[:2], -1, e.head_dim)
            mk, mv = f(e.k_proj, mk), f(e.v_proj, mv)
        n = mk.shape[1]; mk, mv = mk.expand(B, -1, -1, -1).to(k.dtype), mv.expand(B, -1, -1, -1).to(v.dtype)
        # log-gain g on the memory columns: softmax over duplicated mass = shift of logits; done by splitting the softmax
        A = self.m; H = A.num_attention_heads; g = H // A.num_key_value_heads
        K = torch.cat([k, mk], 1).repeat_interleave(g, 2).float().transpose(1, 2); V = torch.cat([v, mv], 1).repeat_interleave(g, 2).transpose(1, 2)
        s = q.float().transpose(1, 2) @ K.transpose(2, 3) * hd ** -.5
        s[..., -n:] += M["gain"]
        mm = torch.cat([mask[:, None], torch.ones(*mask.shape[:2], n, dtype=torch.bool, device=mask.device)[:, None].expand(-1, 1, -1, -1)], -1)
        p = s.masked_fill(~mm, torch.finfo(s.dtype).min).softmax(-1).to(V.dtype)
        return (p @ V).transpose(1, 2).reshape(B, -1, H * hd)

    # --- prefills --------------------------------------------------------------------------------------------------------
    def _prefix(self, E, lang, pad):
        """prefix with other words: images and state kept, instruction tokens replaced (only for the side cache)."""
        x = lang if torch.is_tensor(lang) else self.emb(torch.tensor(list(lang), device=E.device)) * 960 ** .5
        return torch.cat([E[:, :LANG0], x[None].to(E.device, E.dtype).expand(len(E), -1, -1), E[:, -1:]], 1)

    def _prefill(self, E):
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        P = torch.ones(E.shape[:2], dtype=torch.bool, device=E.device); a = torch.zeros_like(P); a[:, -1] = True
        return self.orig(attention_mask=make_att_2d_masks(P, a), position_ids=torch.cumsum(P, 1) - 1, past_key_values=None, inputs_embeds=[E, None], use_cache=True)[1]

    @torch.no_grad()
    def forward(self, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None):
        if past_key_values is None:
            self.step, self.cur, self.M, self.side = 0, self.spec, None, []
            self.active = False
            out = self.orig(attention_mask=attention_mask, position_ids=position_ids, past_key_values=None, inputs_embeds=inputs_embeds, use_cache=use_cache)
            s, E = self.cur, inputs_embeds[0]
            if s:
                self.side = [self._prefill(self._prefix(E, c, None)) for c in (s.get("ctx") or [])]
                if s.get("mem"):
                    kvs = [self._prefill(self._prefix(E[:1], c, None)) for c in s["mem"]]
                    self.M = {"layers": s.get("layers"), "gain": s.get("gain", 0.0),
                              "kv": {l: tuple(torch.cat([getattr(kv.layers[l], a)[:, :, LANG0:-1] for kv in kvs], 2).transpose(1, 2) for a in ("keys", "values")) for l in range(16)}}
            return out
        s = self.cur; on = s is not None and (s.get("steps") is None or self.step in s["steps"])
        self.active = on and self.M is not None
        kw = dict(inputs_embeds=inputs_embeds, use_cache=use_cache)
        out, kv = self.orig(attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, **kw)
        self.active = False
        if on and self.side:
            h0 = out[1]; h = h0.clone(); x = inputs_embeds[1]; B, n = x.shape[:2]; self.dv = []
            for w, c in zip(s["w"], self.side):
                L = c.layers[0].keys.shape[2]
                am = torch.cat([torch.ones(B, n, L, dtype=torch.bool, device=x.device), attention_mask[:, :, -n:]], -1)
                o, _ = self.orig(attention_mask=am, position_ids=(L + torch.arange(n, device=x.device))[None].expand(B, -1), past_key_values=c, **kw)
                c.crop(L); h = h + w * o[1]
            out = [None, h]
        self.step += 1
        return out, kv
