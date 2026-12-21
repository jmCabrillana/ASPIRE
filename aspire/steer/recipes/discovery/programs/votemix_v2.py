"""Vote mixer: mute the picture's remembered place, amplify the sentence's, from the start until the fingers close (R15)."""
DESCRIPTION = "spectral vote mixer: agentview place vote x0, instruction place vote x2, modes 0-2, reach only"
N_ACTION_STEPS = 10
import numpy as np
from steerlib import votemix
from steer.library import ROOT
GAINS, ROT, LAST = (0., 1., 2., 2.), None, 3


def setup(ctx):
    ctx.memory["mix"] = votemix.VoteMixer(ctx, np.load(ROOT / "directions" / "votemix_mu_spatial.npy"), GAINS, ROT)
    ctx.memory.update(closed=False, n=0)


def program(t, obs, internals, ctx):
    m = ctx.memory
    on = not m["closed"] and m["n"] <= LAST
    m["mix"].phase = m["n"] if on else None
    ctx.log("mix", {"phase": m["n"], "on": on, "eef": np.asarray(obs["robot0_eef_pos"])})
    m["n"] += 1


def on_step(t, obs, action, ctx):
    if action[6] > 0: ctx.memory["closed"] = True
