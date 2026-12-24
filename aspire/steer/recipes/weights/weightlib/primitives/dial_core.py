"""lens_dial: closed-loop dials and the actuator-level survival check.

speed(gain, layer=0)          closed-loop SPEED dial = write.axis_gain on x, y, z together (alpha = gain - 1), appended at the LAST flow
                              step (imports write_axis; 6 bias-free SwiGLU units). gain=1 -> no units (null).
titrate(sites, heads, gain)   graded lesion of a named unit / head set (imports lesion_core.build); kept here only as the dial entry.
actuator(chunk, n)            what the robot executes from a planned chunk under replanning every n steps: clip(xyz/rot, -1, 1) and
                              sign(grip) of the first n tokens (robosuite OSC clips, PandaGripper uses sign(action) only).
survival(base, edited, n)     the SURVIVAL RULE as a number: executed-prefix change / full raw-chunk change, per action group.
                              ~0 -> the edit is erased by the actuator or by replanning before it is executed.
"""
import numpy as np
from weightlib.primitives import write_axis as W, lesion_core as L

def speed(model=None, gain=1.0, layer=0, calib="lens_write/data/calib.npz", up_override=None):
    al = float(gain) - 1.0
    if al == 0: return {"deltas": {}, "grow": [], "notes": "dial_core.speed null (gain=1)"}
    ups = up_override or {}
    grow = sum([W.axis_gain(None, ax, al, layer=layer, calib=calib, up_override=ups.get(ax))["grow"] for ax in "xyz"], [])
    return {"deltas": {}, "grow": grow, "notes": f"dial_core.speed gain={gain} layer={layer} (axis_gain xyz alpha={al})"}

def titrate(model, sites=(), heads=(), gain=1.0):
    if gain == 1.0: return {"deltas": {}, "grow": [], "notes": "dial_core.titrate null (gain=1)"}
    return L.build(model, sites, gain, heads, gain)

def actuator(chunk, n):
    a = np.asarray(chunk, np.float64)[..., :n, :]
    return np.concatenate([np.clip(a[..., :6], -1, 1), np.sign(a[..., 6:7])], -1)

def survival(base, edited, n):
    """returns dict: xyz = |d executed displacement (clipped, first n)| / |d raw displacement (all 50)|, grip = fraction of the first n
    tokens whose executed gripper sign changes, raw_grip = mean |d grip| over the whole chunk."""
    b, e = np.asarray(base, np.float64), np.asarray(edited, np.float64)
    dx_exec = np.linalg.norm(actuator(e, n)[..., :3].sum(-2) - actuator(b, n)[..., :3].sum(-2), axis=-1)
    dx_raw = np.linalg.norm(e[..., :3].sum(-2) - b[..., :3].sum(-2), axis=-1) * n / b.shape[-2]
    flips = (actuator(e, n)[..., 6] != actuator(b, n)[..., 6]).mean(-1)
    return dict(xyz=dx_exec / np.maximum(dx_raw, 1e-9), grip=flips, raw_grip=np.abs(e[..., 6] - b[..., 6]).mean(-1))

def when_speed(model=None, cond="reach", gain=0.5, layer=4, calib="lens_write/data/calib.npz", T=4.0, gate_override=None):
    """PHASE-GATED pace dial: on tokens where the (fitted) condition reader is on, scale the planned x,y,z by `gain`.
    2 units per axis: gate = condition ramp a*(w_cond.n - theta c.n) (write_axis.build convention), up = plan reader for the axis
    (fitted, L{layer}_plan), down = (gain-1) * pinv(J_L{layer}_all)[:, axis]. No flow-step gate (it would need a 3-way product), so
    writes happen at every flow step; early-step writes are largely erased by the flow (write lens), the last ones dominate."""
    import torch
    al = float(gain) - 1.0
    if al == 0: return {"deltas": {}, "grow": [], "notes": "dial_core.when_speed null (gain=1)"}
    C = np.load(calib); c = C[f"L{layer}_c"]; w = C[f"L{layer}_cond_{cond}"] if gate_override is None else gate_override
    lo, hi = C[f"L{layer}_cond_{cond}_range"]; theta = hi; a = (T + 6) / max(1e-3, C[f"L{layer}_cond_{cond}_onq"] - theta)
    Jp = np.linalg.pinv(C[f"J_L{layer}_all"]); grow = []
    for ax in "xyz":
        e = np.zeros(7); e[W.AX[ax]] = al; r = Jp @ e; u = C[f"L{layer}_plan"][:, W.AX[ax]]
        w_, c_, r_, u_ = (torch.as_tensor(np.asarray(v, np.float64)) for v in (w, c, r, u))
        g1 = a * (w_ - theta * c_); g2 = g1 - T * c_
        grow.append(dict(mlp=W.MLP.format(layer), gate=torch.stack([g1, g2]).float(), up=torch.stack([u_, u_]).float(),
                         down=torch.stack([r_ / T, -r_ / T], 1).float()))
    return {"deltas": {}, "grow": grow, "notes": f"dial_core.when_speed cond={cond} gain={gain} layer={layer}"}
