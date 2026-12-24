"""clock lens · primitive `shift_write(L, gate)`: an output-stage TIME SHIFT of the plan (endpoint-preserving advance), optionally phase-gated.

On the last flow step every planned token t gets  a_t -> a_t + (a_{t+L} - a_t)  on the chosen axes, i.e. the plan is advanced by L steps
(query_clock's effect, built at the output instead of the query). Per axis 2 appended SwiGLU units in the expert MLP of `layer`:
    out = ramp(s) * (q_axis . z) * r_axis
q_axis = FITTED ridge reader of the shift (a_{t+L} - a_t)[axis] AND last flow step (target = shift * 1[step=9], fit over all 10 flow
steps on frozen development frames: lens_write capture (128 frames x 50 tokens) + lens_clock cap_fit (160 frames x 10 tokens, L4 only)),
r_axis = min-norm column pinv(J_layer_s9)[:, axis] (lens_write calib).
layer=0: ungated (ramp = L0 last-step ramp; conditions are not readable at L0). layer=4: ramp = phase reader ramp (clock_speed.phase_reader).
Null: L=0 -> no units. Controls: ctrl='rand' random columns of the same norm."""
import numpy as np, torch
from weightlib.primitives import write_axis as wa, clock_gated as cg, clock_speed as cs

def shift_reader(L, layer, lam=1e-2, last_only=False):
    C = np.load("lens_write/data/capture.npz"); X = [C[f"n{layer}"][:, :, ::2]]; A = [C["actions"][:, ::2]]
    tok = [np.arange(0, 50, 2)]
    if layer == 4:
        F = np.load("lens_clock/out/cap_fit.npz"); X.append(F["z5"]); A.append(F["actions"]); tok.append(np.arange(0, 50, 5))
    XX, YY = [], []
    for x, a, t, src in zip(X, A, tok, (C["actions"], ) + ((np.load("lens_clock/out/cap_fit.npz")["actions"],) if layer == 4 else ())):
        full = src; Y = np.concatenate([full[:, L:], np.repeat(full[:, -1:], L, 1)], 1) - full; Y = Y[:, t]
        T = np.zeros(x.shape[:3] + (7,)); T[:, 9] = Y
        if last_only: x, T = x[:, 9:], T[:, 9:]
        XX.append(x.reshape(-1, x.shape[-1]).astype(np.float64)); YY.append(T.reshape(-1, 7))
    return cg.ridge(np.concatenate(XX), np.concatenate(YY), lam)

def build(model=None, L=3, gate=None, layer=0, axes=("x", "y", "z"), T=4.0, ctrl="edit", seed=0, calib="lens_write/data/calib.npz",
          acts="lens_clock/out/cap_fit.npz", dtype=torch.float32):
    if L == 0: return {"deltas": {}, "grow": [], "notes": "shift_write null (L=0)"}
    K = np.load(calib); Jp = np.linalg.pinv(K[f"J_L{layer}_s9"]); c = K[f"L{layer}_c"]
    if layer == 0:
        W = shift_reader(L, 0, lam=1e-3, last_only=True); w = K["L0_w9"]; on_min, off_max = K["L0_w9_range"]; th = (on_min + off_max) / 2
        G1 = (T + 6) / (on_min - th) * (w - th * c)   # L0 last-step ramp; same construction as lens_clock/build_shift.py (simulated set7)
    else:
        W = shift_reader(L, layer)
        if gate is None: G1 = (T + 6) * c
        else:
            g, c, theta, a = cs.phase_reader(acts, gate, steps=(9,), lam=.1, T=T); G1 = a * (g - theta * c)
    rng = np.random.default_rng(seed); grow = []
    for ax in axes:
        j = wa.AX[ax]; r = Jp[:, j]
        if ctrl == "rand": v = rng.standard_normal(r.shape); r = v / np.linalg.norm(v) * np.linalg.norm(r)
        G2 = G1 - T * c; u = W[:, j]
        grow.append(dict(mlp=wa.MLP.format(layer), gate=torch.as_tensor(np.stack([G1, G2]), dtype=dtype),
                         up=torch.as_tensor(np.stack([u, u]), dtype=dtype), down=torch.as_tensor(np.stack([r / T, -r / T], 1), dtype=dtype)))
    return {"deltas": {}, "grow": grow, "notes": f"clock.shift_write L={L} layer={layer} gate={gate} axes={axes} ctrl={ctrl}"}
