"""Frame shift: move the world the network perceives instead of the arm. To extend a trained skill by a displacement d (metres, robot frame), tell the
network that hand and scene are both displaced by -d: (1) proprioception: closed-form vector -W_state[:, axis] * d / std added to the
state token; (2) agentview: the grid of SigLIP patch embeddings is shifted by the image displacement of d (in patches of 8 raw px), BEFORE
the position embeddings; (3) the wrist camera moves with the hand, so its tokens need nothing. The instruction, the images and the
actions are untouched.

    fs = FrameShift(policy); fs.install(ctx)          # or fs.attach() offline
    fs.set(state=(0, 0, .07), rows=3, cols=0)         # what is ADDED to the believed hand position; rows > 0 moves the scene up
"""
import torch
import torch.nn.functional as F


class FrameShift:
    def __init__(self, policy, obs=None):
        self.m = policy.policy.model
        self.vis = self.m.vlm_with_expert.get_vlm_model().vision_model.embeddings.patch_embedding
        self.scale = state_scale(policy, obs) if obs is not None else None
        self.policy = policy
        self.cam = 0; self.set()

    def set(self, state=(0, 0, 0), rows=0.0, cols=0.0, wrist_rows=0.0, wrist_cols=0.0):
        self.d = tuple(float(x) for x in state); self.rc = [(float(rows), float(cols)), (float(wrist_rows), float(wrist_cols))]

    def calibrate(self, obs):
        if self.scale is None:
            self.scale = state_scale(self.policy, obs)

    def _state(self, mod, inp, out):
        self.cam = 0                                        # the state is embedded once per chunk, after both images
        if not any(self.d):
            return None
        v = mod.weight[:, :3].float() @ torch.tensor([a * b for a, b in zip(self.d, self.scale)], device=out.device)
        return out + v.to(out.dtype)

    def _patch(self, mod, inp, out):
        r, c = self.rc[min(self.cam, 1)]; self.cam += 1
        return None if r == 0 and c == 0 else shift(out, r, c)

    def attach(self):
        return [self.m.state_proj.register_forward_hook(self._state), self.vis.register_forward_hook(self._patch)]

    def install(self, ctx):
        ctx.hook(self.m.state_proj, self._state); ctx.hook(self.vis, self._patch)


def shift(x, r, c):
    """(B, C, H, W) patch grid moved up by r rows and left by c columns; the border is repeated; fractions interpolate."""
    H, W = x.shape[-2:]
    def ax(x, s, n, dim):
        if s == 0:
            return x
        p = torch.arange(n, device=x.device) + s
        lo = p.floor().long(); w = (p - lo).to(x.dtype).view(-1, 1) if dim == -2 else (p - lo).to(x.dtype)
        return x.index_select(dim, lo.clamp(0, n - 1)) * (1 - w) + x.index_select(dim, (lo + 1).clamp(0, n - 1)) * w
    return ax(ax(x, r, H, -2), c, W, -1)


def state_scale(policy, obs):
    """Normalised state units per metre for x, y, z (measured on the preprocessor)."""
    b = lambda o: policy.pre(policy.batch(o, "x"))["observation.state"][0].float()
    o2 = dict(obs); o2["robot0_eef_pos"] = obs["robot0_eef_pos"] + 1e-1
    return ((b(o2) - b(obs))[:3] / .1).tolist()


class SceneGuidance:
    """Guidance between two of the model's OWN velocity fields: v = v_real + w * (v_shifted - v_real), where v_shifted is predicted with the agentview
    patch grid moved by (rows, cols). w = 1 is the plain frame shift, w > 1 exaggerates what the shift changes and leaves the rest alone.
    Both fields are evaluated at the same noisy action, at every flow step in `steps`. (The combination is made on the expert's last hidden state;
    the velocity is a linear read-out of it, so this equals combining velocities.)"""

    def __init__(self, policy):
        self.model = policy.policy.model; self.vx = self.model.vlm_with_expert
        self.vis = self.vx.get_vlm_model().vision_model.embeddings.patch_embedding
        self.orig = self.vx.forward; self.imgs = []; self.alt = None; self.sh = (0, 0); self.on = None
        self.set()

    def set(self, w=0.0, rows=0.0, cols=0.0, wrist_rows=0.0, wrist_cols=0.0, steps=range(10)):
        self.w, self.rc, self.steps = float(w), [(float(rows), float(cols)), (float(wrist_rows), float(wrist_cols))], set(steps)

    def _patch(self, mod, inp, out):
        if self.on is None:
            self.imgs.append(inp[0]); self.imgs = self.imgs[-2:]
            return None
        return shift(out, *self.on)

    def forward(self, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None):
        kw = dict(attention_mask=attention_mask, position_ids=position_ids, use_cache=use_cache)
        if past_key_values is None:
            self.alt, self.step = None, 0
            if self.w and any(any(r) for r in self.rc):
                e = inputs_embeds[0].clone()
                for i, rc in enumerate(self.rc):
                    if any(rc):
                        self.on = rc
                        try:
                            z = self.vis_embed(self.imgs[i])
                        finally:
                            self.on = None
                        e[:, 64 * i:64 * (i + 1)] = z.to(e.dtype)
                _, self.alt = self.orig(past_key_values=None, inputs_embeds=[e, None], **kw)
            return self.orig(past_key_values=None, inputs_embeds=inputs_embeds, **kw)
        n = past_key_values.get_seq_length()
        out, kv = self.orig(past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kw)
        if self.alt is not None and self.step in self.steps:
            o2, _ = self.orig(past_key_values=self.alt, inputs_embeds=inputs_embeds, **kw)
            self.alt.crop(n)
            out = [out[0], out[1] + self.w * (o2[1] - out[1])]
        self.step += 1
        return out, kv

    def vis_embed(self, img):
        z = self.vx.embed_image(img)
        return z * z.shape[-1] ** .5

    def attach(self):
        self.vx.forward = self.forward
        return self.vis.register_forward_hook(self._patch)

    def install(self, ctx):
        ctx.patch(self.vx, "forward", self.forward); ctx.hook(self.vis, self._patch)


class ShiftSearch(SceneGuidance):
    """Look-ahead on top of SceneGuidance: plans(obs, cands) returns the VLA's own (K, 50, 7) unnormalised chunks for K candidate scene shifts
    (w, rows, wrist_rows) in two batched passes, with the flow noise that the next real call will draw."""
    cands = None
    columns = False                      # True: the same amounts sideways (control)

    def _patch(self, mod, inp, out):
        if self.on is None or self.cands is None:
            return super()._patch(mod, inp, out)
        return torch.cat([shift(out[k:k + 1], *((0, r) if self.columns else (r, 0))) for k, r in enumerate(self.on)])

    def set(self, w=0.0, rows=0.0, wrist_rows=0.0, **kw):
        if self.columns:
            return super().set(w=w, cols=rows, wrist_cols=wrist_rows, **kw)
        super().set(w=w, rows=rows, wrist_rows=wrist_rows, **kw)

    def forward(self, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None):
        if self.cands is None:
            return super().forward(attention_mask, position_ids, past_key_values, inputs_embeds, use_cache)
        kw = dict(attention_mask=attention_mask, position_ids=position_ids, use_cache=use_cache)
        if past_key_values is None:
            e = inputs_embeds[0].clone()
            for i in (0, 1):
                self.on = [c[1 + i] for c in self.cands]
                try:
                    e[:, 64 * i:64 * (i + 1)] = self.vis_embed(self.imgs[i]).to(e.dtype)
                finally:
                    self.on = None
            _, self.alt = self.orig(past_key_values=None, inputs_embeds=[e, None], **kw)
            return self.orig(past_key_values=None, inputs_embeds=inputs_embeds, **kw)
        n = past_key_values.get_seq_length()
        out, kv = self.orig(past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kw)
        o2, _ = self.orig(past_key_values=self.alt, inputs_embeds=inputs_embeds, **kw)
        self.alt.crop(n)
        w = torch.tensor([c[0] for c in self.cands], device=o2[1].device, dtype=o2[1].dtype).view(-1, 1, 1)
        return [out[0], out[1] + w * (o2[1] - out[1])], kv

    @torch.no_grad()
    def plans(self, policy, obs, instruction, cands):
        K = len(cands); b = policy.batch(obs, instruction)
        b = {k: (v * K if isinstance(v, list) else v.expand(K, *v.shape[1:])) for k, v in b.items()}
        dev = next(self.model.parameters()).device
        rng, crng = torch.cuda.get_rng_state(dev), torch.get_rng_state()
        noise = self.model.sample_noise((1, 50, self.model.config.max_action_dim), dev).expand(K, -1, -1)
        self.cands = [(c + (0, 0, 0))[:3] for c in cands]
        try:
            a = policy.policy._get_action_chunk(policy.policy._prepare_batch(policy.pre(b)), noise)
        finally:
            self.cands = None; torch.cuda.set_rng_state(rng, dev); torch.set_rng_state(crng)
        return torch.stack([policy.post(a[:, i]).float().cpu() for i in range(a.shape[1])], 1)
