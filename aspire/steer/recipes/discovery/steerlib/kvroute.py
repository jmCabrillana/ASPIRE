"""Token-level routing of the instruction inside SmolVLA. The instruction text is unchanged; the edits act on the prefix KV cache that the
action expert reads (and on which tokens the VLM / the expert may attend to).

Router(vlm_with_expert).spec = None, or a dict:
  hide      list of language positions (0 = first instruction token) treated as padding (attention off, positions closed up)
  swap      {pos: embedding (960,)}: second prefill with these token embeddings; its KV is spliced in according to:
  tokens    language positions whose KV is taken from the second prefill (default: the swapped ones)
  layers    layers spliced (default all 16)
  steps     flow steps (0..9) that read the spliced cache (default all)
  xhide     absolute prefix positions the action expert may not read (the VLM still does; positions unchanged)
  alpha     interpolation weight of the splice (1 = replace)
"""
from __future__ import annotations
import torch

LANG0 = 128


class Router:
    def __init__(self, m):
        self.m, self.orig, self.spec = m, m.forward, None
        self.step = 0; self.alt = None; self.hidden = None

    def _prefill(self, mask, pos, embs, hide):
        mask, pos = mask.clone(), pos.clone()
        if hide:
            idx = [LANG0 + h for h in hide]
            mask[:, idx, :] = False; mask[:, :, idx] = False
            keep = torch.ones(mask.shape[-1], dtype=torch.long, device=pos.device); keep[idx] = 0
            pos = (torch.cumsum(keep, 0) - 1).clamp(min=0)[None].expand_as(pos)
        return self.orig(attention_mask=mask, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None], use_cache=True)

    def forward(self, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None):
        s = self.spec
        if past_key_values is None:                                   # prefix prefill
            self.step, self.alt, self.cur = 0, None, s
            if s is None:
                return self.orig(attention_mask=attention_mask, position_ids=position_ids, past_key_values=None,
                                 inputs_embeds=inputs_embeds, use_cache=use_cache)
            hide = s.get("hide") or []
            out, kv = self._prefill(attention_mask, position_ids, inputs_embeds[0], hide)
            if s.get("swap"):
                e = inputs_embeds[0].clone()
                for p, v in s["swap"].items():
                    e[:, LANG0 + p] = v.to(e.device, e.dtype)
                _, kv2 = self._prefill(attention_mask, position_ids, e, hide)
                toks = s.get("tokens") or list(s["swap"])
                idx = [LANG0 + p for p in toks] if toks != "all" else list(range(kv2.layers[0].keys.shape[2]))
                a = s.get("alpha", 1.0)
                self.alt = {l: (idx, a, kv2.layers[l].keys[:, :, idx].clone(), kv2.layers[l].values[:, :, idx].clone())
                            for l in (s["layers"] if s.get("layers") is not None else range(16))}
            return out, kv
        s = self.cur
        if s is None:
            return self.orig(attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values,
                             inputs_embeds=inputs_embeds, use_cache=use_cache)
        hide = s.get("hide") or []
        if hide:
            attention_mask = attention_mask.clone(); attention_mask[:, :, [LANG0 + h for h in hide]] = False
            position_ids = position_ids - len(hide)
        if s.get('xhide') is not None:
            attention_mask = attention_mask.clone(); attention_mask[:, :, s['xhide']] = False
        saved = []
        st = s.get("steps")
        if self.alt is not None and (st is None or self.step in st):
            for l, (idx, a, k, v) in self.alt.items():
                L = past_key_values.layers[l]
                saved.append((L, idx, L.keys[:, :, idx].clone(), L.values[:, :, idx].clone()))
                L.keys[:, :, idx] = (1 - a) * L.keys[:, :, idx] + a * k
                L.values[:, :, idx] = (1 - a) * L.values[:, :, idx] + a * v
        out = self.orig(attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values,
                        inputs_embeds=inputs_embeds, use_cache=use_cache)
        for L, idx, k, v in saved:
            L.keys[:, :, idx] = k; L.values[:, :, idx] = v
        self.step += 1
        return out
