"""clock lens · primitive `phase_speed(alpha, gate)`: a PHASE-GATED time dilation of the plan (output stage, expert MLP L4).

Composes lens_write primitives: write_axis.axis_gain (multiplicative write: up row = fitted plan reader, column = min-norm inverse of the
measured L4 Jacobian) with a phase gate in place of the last-flow-step gate. For every axis in `axes` 2 appended SwiGLU units:
    out = (silu(s) - silu(s - T)) / T * (p_axis . z) * r_axis,      s = a (g . z - theta c . z)
g = ridge phase reader at the L4 MLP input (FITTED on frozen frames of development episodes 0-2: 1 for the `gate` phases, 0 otherwise),
theta = off-phase quantile `off_q`, slope a so the on-phase median saturates the ramp. p_axis = plan reader (lens_write calib, fitted),
r_axis = alpha * pinv(J_L4_s9)[:, axis]. Net: in the gated phases the plan's translation commands are scaled by ~(1 + gain*alpha)
(speed: the chunk covers more path per step = the plan advances faster in time); elsewhere unchanged.
gate=None -> always on (= ungated axis_gain at L4 on all flow steps, the reference). Controls: ctrl='rand' -> random column of the same
norm per axis (same gate, same reader); alpha<0 slows. Null parameter: alpha=0 -> no units."""
import numpy as np, torch
from weightlib.primitives import write_axis as wa
from weightlib.primitives import clock_gated as cg

def phase_reader(acts, gate, layer_key='z5', steps=(7, 8, 9), lam=1e-2, off_q=.9, on_q=.5, T=4.0):
    A = dict(np.load(acts)) if isinstance(acts, str) else acts
    X = cg._flat(A[layer_key], steps); lab = np.repeat(np.isin(A['phase'], gate).astype(float), len(steps) * A[layer_key].shape[2])
    r = cg.ridge(X, lab, lam); c = cg.ridge(X, np.ones(len(X)), lam); s = X @ r
    theta = np.quantile(s[lab == 0], off_q); onv = np.quantile(s[lab == 1], on_q); a = (T + 6) / max(1e-3, onv - theta)
    return r, c, theta, a

def fit_last_plan_readers(capture="lens_write/data/capture.npz", layer=4, lam=1e-3, out="lens_clock/out/lastplan_L4.npz"):
    """FITTED 'plan AND last flow step' readers: ridge from the L4 MLP input (all 10 flow steps, every 5th token) to
    planned action * 1[step == 9]. Held-out (every 4th frame): R2 .94-.96 at step 9, rms .03-.1 at steps 0-8 (vs plan rms .23-.50).
    One linear reader thus does the step-AND-content product, so the phase gate can take the SwiGLU gate slot."""
    C = np.load(capture); X = C[f"n{layer}"][:, :, ::5].astype(np.float64); A = C["actions"][:, ::5]
    Y = np.zeros(X.shape[:3] + (7,)); Y[:, 9] = A
    W = cg.ridge(X.reshape(-1, X.shape[-1]), Y.reshape(-1, 7), lam); np.savez(out, P=W); return W

def build(model=None, alpha=0.5, gate=('reach', 'transport'), axes=('x', 'y', 'z'), acts="lens_clock/out/cap_fit.npz",
          calib="lens_write/data/calib.npz", T=4.0, off_q=.9, on_q=.5, ctrl="edit", seed=0, dtype=torch.float32,
          up="last", lastplan="lens_clock/out/lastplan_L4.npz", gate_steps=(9,), gate_lam=0.1):
    if alpha == 0: return {"deltas": {}, "grow": [], "notes": "phase_speed null (alpha=0): no units"}
    C = np.load(calib); Jp = np.linalg.pinv(C["J_L4_s9"])
    Pl = np.load(lastplan)["P"] if up == "last" else C["L4_plan"]       # 'last': plan AND last-step reader; 'plan': step-9 plan reader at every step
    if gate is None:
        c = C["L4_c"]; g = np.zeros_like(c); theta = -1.0; a = T + 6
    else:
        g, c, theta, a = phase_reader(acts, gate, steps=gate_steps, lam=gate_lam, off_q=off_q, on_q=on_q, T=T)
    rng = np.random.default_rng(seed); grow = []
    for ax in axes:
        j = wa.AX[ax]; r = alpha * Jp[:, j]
        if ctrl == "rand": v = rng.standard_normal(r.shape); r = v / np.linalg.norm(v) * np.linalg.norm(r)
        G1 = a * (g - theta * c); G2 = G1 - T * c; u = Pl[:, j]
        grow.append(dict(mlp=wa.MLP.format(4), gate=torch.as_tensor(np.stack([G1, G2]), dtype=dtype),
                         up=torch.as_tensor(np.stack([u, u]), dtype=dtype), down=torch.as_tensor(np.stack([r / T, -r / T], 1), dtype=dtype)))
    return {"deltas": {}, "grow": grow, "notes": f"clock.phase_speed alpha={alpha} gate={gate} axes={axes} ctrl={ctrl}"}
