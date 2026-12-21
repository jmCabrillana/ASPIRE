"""Scene-shift guidance with look-ahead (libero_goal_task 0, "open the bottom drawer": trained on the drawer above).
The arm is never pushed. The network is shown (patch-embedding grids only) a scene displaced by a few patches, and the flow sampler integrates
v_real + W (v_shifted - v_real), both velocities being the VLA's own. Before each chunk the VLA predicts its chunk under a few displacements, with the
noise of the coming call; the one whose next 10 steps follow the TRAINED approach lowered by one drawer is used. Off once the handle is hooked."""
import numpy as np
from steerlib.frameshift import ShiftSearch
DESCRIPTION = "guidance between the VLA's own velocities for the real and a displaced scene, displacement chosen by look-ahead"
Y = [-.145, -.124, -.10, -.078, -.02]; Z = [1.036, 1.062, 1.078, 1.091, 1.104]    # trained middle-drawer approach: height vs y (goal 0, 3 episodes)
DROP = .072             # drawer spacing = trained hook height top (1.106) - middle (1.034)
W = 2.0                 # guidance weight
CANDS = [(0, 0, 0)] + [(W, r, w) for r in (-3, 0, 3) for w in (-4, 0, 4) if r or w] + [(W, 4.5, 0), (W, 4.5, 6)]    # (w, agentview rows, wrist rows)
APPLY = lambda c: c     # controls override this
COLS = False


def zref(y):
    return np.interp(y, Y, Z) - DROP


def setup(ctx):
    sg = ctx.memory["sg"] = ShiftSearch(ctx.policy); sg.install(ctx); ctx.memory["off"] = False


def program(t, obs, internals, ctx):
    m = ctx.memory; sg = m["sg"]; sg.columns = COLS; sg.set(); x, y, z = obs["robot0_eef_pos"]; err = (z - zref(y)) * 100
    if y < -.137 and err < 1.5: m["off"] = True                    # hooked: the frozen VLA presses and pulls
    if m["off"] and z < .94: m["off"] = False                      # slipped below the bar
    if m["off"] or t > 250:
        ctx.log("s", ["off", err]); return
    if x < -.07 and z > 1.1:
        c = APPLY((W, 3, 0)); sg.set(w=c[0], rows=c[1], wrist_rows=c[2]); ctx.log("s", ["far", err]); return
    a = sg.plans(ctx.policy, obs, ctx.instruction, CANDS).numpy()
    q = obs["robot0_eef_pos"] + np.cumsum(np.clip(a[:, :10, :3], -1, 1) * .0095, 1); q[..., 2] = np.maximum(q[..., 2], .905)
    e = np.abs(q[..., 2] - zref(q[..., 1])) * 100                    # height error along each plan, cm
    cost = (.5 * e[:, 4] + e[:, -1] + .15 * np.clip(q[:, -1, 1] + .137, 0, None) * 100
            + .3 * np.clip(np.abs(q[:, -1, 0] - .03) - .04, 0, None) * 100 + .2 * (np.arange(len(CANDS)) > 0))
    k = int(np.argmin(cost)); c = APPLY(CANDS[k]); sg.set(w=c[0], rows=c[1], wrist_rows=c[2])
    ctx.log("s", [list(map(float, c)), err, np.round(cost, 1).tolist(), np.round(q[k, -1], 3).tolist()])
