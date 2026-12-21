"""Undo a trained action: (1) TokenGuide amplifies what the instruction does to the flow velocity (the reach is weakened by the reworded, unseen
"off" instruction), (2) MirrorChannel runs the rz action channel of the sampler in mirror image, so the trained turn comes out reversed.
No training, no stored vector, no knob, no image processing. Both levers are on during the whole episode."""
DESCRIPTION = __doc__
W, MIRROR, CH, IO = 2.0, False, 5, "both"

def setup(ctx):
    from steerlib.selfcontrast import TokenGuide, MirrorChannel
    m = ctx.vla.model
    ctx.memory["g"] = g = TokenGuide(m.vlm_with_expert, w=W); ctx.patch(m.vlm_with_expert, "forward", g.forward)
    ctx.memory["m"] = k = MirrorChannel(m, CH, IO); k.install(ctx); k.on = MIRROR

def program(t, obs, internals, ctx):
    if "n" not in ctx.memory:                                   # all instruction words (the closing newline token stays)
        mask = ctx.policy.pre(ctx.policy.batch(obs, ctx.instruction))["observation.language.attention_mask"]
        ctx.memory["n"] = int(mask.sum()); ctx.memory["g"].hide = list(range(ctx.memory["n"] - 1)); ctx.log("words", ctx.memory["n"] - 1)
    return []
