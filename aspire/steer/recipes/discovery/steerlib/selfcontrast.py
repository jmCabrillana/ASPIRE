"""Two sampler-level levers with no training and no stored vector (discovery run "undo").

TokenGuide: velocity guidance between two of the VLA's OWN predictions, with and without some instruction tokens:
    v = v_hidden + w (v_full - v_hidden),  w = 1 frozen, w > 1 amplifies what these words do, w < 1 weakens it.
  The prefix is prefilled twice (all tokens / tokens hidden as padding); at each flow step the expert runs on both caches and its last
  hidden states are extrapolated (action_out_proj is affine, so this is exactly guidance on the velocity).
MirrorChannel: conjugation of the flow field by a sign flip of one action channel, v'(x) = S v(S x): flip the channel's column of
  action_in_proj AND its row of action_out_proj. The sampler then integrates the mirror image of the trained motion."""
from __future__ import annotations
import torch
from steerlib.kvroute import Router

LANG0 = 128


class TokenGuide(Router):
    def __init__(self, m, hide=(1,), w=1.0, steps=None):
        super().__init__(m); self.hide, self.w, self.gsteps = list(hide), w, steps

    def forward(self, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None):
        call = lambda mask, pos, kv: self.orig(attention_mask=mask, position_ids=pos, past_key_values=kv, inputs_embeds=inputs_embeds,
                                               use_cache=use_cache)
        if past_key_values is None:
            self.step = 0; self.kv0 = None
            out = call(attention_mask, position_ids, None)
            if self.w != 1.0:
                _, self.kv0 = self._prefill(attention_mask, position_ids, inputs_embeds[0], self.hide)
            return out
        on = self.kv0 is not None and (self.gsteps is None or self.step in self.gsteps); self.step += 1
        n = past_key_values.get_seq_length()
        out, kv = call(attention_mask, position_ids, past_key_values)
        if not on:
            return out, kv
        mask = attention_mask.clone(); mask[:, :, [LANG0 + h for h in self.hide]] = False
        out0, _ = call(mask, position_ids - len(self.hide), self.kv0)
        self.kv0.crop(n)
        return [None, out0[1] + self.w * (out[1] - out0[1])], kv


class MirrorChannel:
    """install(hook) with ctx.hook or a module-hook registrar; .on switches it per chunk."""
    def __init__(self, model, ch=5, io="both"):
        self.m, self.ch, self.io, self.on = model, ch, io, False

    def _in(self, mod, inp):
        if not self.on or self.io == "out": return None
        x = inp[0].clone(); x[..., self.ch] *= -1; return (x,)

    def _out(self, mod, inp, out):
        if not self.on or self.io == "in": return None
        out = out.clone(); out[..., self.ch] *= -1; return out

    def install(self, ctx):
        ctx.hook(self.m.action_in_proj, self._in, pre=True); ctx.hook(self.m.action_out_proj, self._out)
