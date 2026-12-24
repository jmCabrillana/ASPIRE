"""write_axis: weight-edit primitives that WRITE the planned action (lens_write).

axis_write(axis, amount, layer, steps)       2 appended bias-free SwiGLU units in expert MLP `layer`: a clipped ramp gate
                                             (silu(g) - silu(g-T))/T times a constant reader c.n (~1) times a column r.
when_write(cond, axis, amount, layer, ...)   same unit with the gate on a condition reader (gripper open, hand high, task key ...).

Gate g = a * (w.n - theta * c.n): w = step reader (flow step 9 vs 0-8) or condition reader, c = constant reader (c.n ~ 1 on all
tokens, all steps). 'all' steps: w = 0, theta = -1 (always on). The ramp saturates at T, so an on token writes exactly r*(c.n),
an off token (g <= -6) writes < 0.4 % of r.
Column r = amount_per_token * pinv(J)[:, axis], J = (7 x 720) mean Jacobian of the planned action (mean over 50 tokens) for a constant
residual write after MLP `layer` at the gated flow steps (measured offline by autograd: lens_write/jobs/jac.py). Min-norm with all 7
action dims constrained, so first-order cross-talk is zero by construction.
Calibration bundle (offline, frozen model): lens_write/data/calib.npz (readers per layer, Jacobians, gate score ranges).
amount: x,y,z = chunk endpoint shift in metres (E42: 50 clipped commands x 0.0095 m); rx,ry,rz = sum of first 10 commands (rad);
grip = mean command. Fitted components: c, w (ridge probes on 64 train observations) - labelled 'fitted'."""
import numpy as np, torch
AX = dict(x=0, y=1, z=2, rx=3, ry=4, rz=5, grip=6)
MLP = "model.vlm_with_expert.lm_expert.layers.{}.mlp"

def per_token(axis, amount):
    j = AX[axis]; return amount / (50 * .0095) if j < 3 else (amount / 10 if j < 6 else amount)

def column(J, axis, amount):
    """min-norm residual write that moves action dim `axis` by amount (per token) and holds the other 6 dims (first order)."""
    e = np.zeros(7); e[AX[axis]] = per_token(axis, amount)
    return np.linalg.pinv(J) @ e

def ramp_units(w, c, theta, a, T, r, dtype=torch.float32):
    """2 SwiGLU units: out = (silu(g) - silu(g - T)) / T * (c.n) * r, g = a*(w.n - theta*c.n)."""
    w, c, r = (torch.as_tensor(np.asarray(v, np.float64)) for v in (w, c, r))
    g1 = a * (w - theta * c); g2 = g1 - T * c
    G = torch.stack([g1, g2]); U = torch.stack([c, c]); D = torch.stack([r / T, -r / T], 1)
    return dict(gate=G.to(dtype), up=U.to(dtype), down=D.to(dtype))

def build(model=None, axis="x", amount=0.03, layer=4, steps="last", cond=None, cond_theta=None, calib="lens_write/data/calib.npz",
          a=None, T=4.0, J=None, dtype=torch.float32, direction=None, tokens=None, last=False):
    """returns {"deltas": {}, "grow": [ {mlp, gate, up, down} ]}  (format of recipes/weights/apply.py)
    steps: 'last' (flow step 9 only, gated by the step reader) or 'all'.  cond: name of a condition reader in calib (then steps='all').
    direction: optional override of r's direction (controls: random / shuffled), rescaled to the designed norm."""
    C = np.load(calib)
    c = C[f"L{layer}_c"]
    if cond is not None:
        w = C[f"L{layer}_cond_{cond}"]; lo, hi = C[f"L{layer}_cond_{cond}_range"]   # hi: max score on tokens that must stay off
        theta = cond_theta if cond_theta is not None else hi; steps_key = "s9" if last else "all"
        a = a if a is not None else (T + 6) / max(1e-3, C[f"L{layer}_cond_{cond}_onq"] - theta)
    elif steps == "last":
        w = C[f"L{layer}_w9"]; on_min, off_max = C[f"L{layer}_w9_range"]; theta = (on_min + off_max) / 2; steps_key = "s9"
        a = a if a is not None else (T + 6) / max(1e-3, on_min - theta)
    else:
        w = np.zeros_like(c); theta = -1.0; steps_key = "all"; a = a if a is not None else T + 6
    if J is None: J = C[f"J_L{layer}_{steps_key}"]
    r = column(J, axis, amount)
    if direction is not None:
        d = np.asarray(direction, np.float64); r = d / (np.linalg.norm(d) + 1e-12) * np.linalg.norm(r)
    u = ramp_units(w, c, theta, a, T, r, dtype)
    if cond is not None and last:   # AND(cond, last flow step) by the SwiGLU product: gate = cond ramp, up = step-9 indicator (w9.n + c.n)/2
        up = torch.as_tensor((C[f"L{layer}_w9"] + c) / 2, dtype=dtype); u["up"] = torch.stack([up, up])
    if tokens is not None:   # chunk-position gate: up = token indicator (tokens < k), fitted reader L{layer}_tok{k}; k in (10, 25)
        up = torch.as_tensor((C[f"L{layer}_tok{tokens}"] + c) / 2, dtype=dtype); u["up"] = torch.stack([up, up])
    if amount == 0 and direction is None: return {"deltas": {}, "grow": [], "notes": "write_axis null (amount=0): no units"}
    return {"deltas": {}, "grow": [dict(mlp=MLP.format(layer), **u)],
            "notes": f"write_axis axis={axis} amount={amount} layer={layer} steps={steps} cond={cond} a={a:.2f} theta={theta:.3f}"}

def save(edit, path):
    torch.save({"deltas": edit["deltas"], "grow": edit["grow"], "notes": edit["notes"]}, path)

def axis_gain(model=None, axis="x", alpha=0.5, layer=0, calib="lens_write/data/calib.npz", T=4.0, dtype=torch.float32, up_override=None):
    """MULTIPLICATIVE write: on flow step 9 add alpha * a_axis(token) along the axis column, where a_axis(token) is the planned action
    read linearly at the MLP input (fitted ridge reader, R2 .99 at expert L0/L4 on step 9). Net effect: the plan's command on `axis`
    is scaled by (1 + alpha) token by token (translation axes: a speed gain on that axis; alpha=-1: freeze the axis)."""
    if alpha == 0: return {"deltas": {}, "grow": [], "notes": "axis_gain null (alpha=0): no units"}
    C = np.load(calib); c = C[f"L{layer}_c"]; w = C[f"L{layer}_w9"]; on_min, off_max = C[f"L{layer}_w9_range"]
    theta = (on_min + off_max) / 2; a = (T + 6) / max(1e-3, on_min - theta)
    J = C[f"J_L{layer}_s9"]; e = np.zeros(7); e[AX[axis]] = alpha; r = np.linalg.pinv(J) @ e       # per unit of planned action
    u = C[f"L{layer}_plan"][:, AX[axis]] if up_override is None else up_override
    w_, c_, r_, u_ = (torch.as_tensor(np.asarray(v, np.float64)) for v in (w, c, r, u))
    g1 = a * (w_ - theta * c_); g2 = g1 - T * c_
    G = torch.stack([g1, g2]); U = torch.stack([u_, u_]); D = torch.stack([r_ / T, -r_ / T], 1)
    return {"deltas": {}, "grow": [dict(mlp=MLP.format(layer), gate=G.to(dtype), up=U.to(dtype), down=D.to(dtype))],
            "notes": f"axis_gain axis={axis} alpha={alpha} layer={layer}"}

def plan_affine(model=None, M=None, b=None, layer=0, calib="lens_write/data/calib.npz", T=4.0, dtype=torch.float32, steps="last"):
    """On flow step 9, replace the planned action a (7-dim, per token) by a + (M a + b): one 2-unit ramp per output axis i with
    up = sum_k M[i,k] * plan_reader_k (+ b_i * c).  M=0,b=e_i*d -> axis_write; M=alpha*E_ii -> axis_gain; M = R(theta)-I on (x,y)
    -> rotate the whole translation plan about z.  M, b in action units (unnormalized commands)."""
    C = np.load(calib); c = C[f"L{layer}_c"]; Pl = C[f"L{layer}_plan"]
    if steps == "last":
        w = C[f"L{layer}_w9"]; on_min, off_max = C[f"L{layer}_w9_range"]; theta = (on_min + off_max) / 2; a = (T + 6) / max(1e-3, on_min - theta)
        Jp = np.linalg.pinv(C[f"J_L{layer}_s9"])
    else:   # all flow steps, always on (L15: linear write range; the last-step gate is not readable there)
        w = np.zeros_like(c); theta = -1.0; a = T + 6; Jp = np.linalg.pinv(C[f"J_L{layer}_all"])
    M = np.zeros((7, 7)) if M is None else np.asarray(M, float); b = np.zeros(7) if b is None else np.asarray(b, float)
    grow = []
    for i in range(7):
        if not M[i].any() and b[i] == 0: continue
        u = Pl @ M[i] + b[i] * c; e = np.zeros(7); e[i] = 1.0; r = Jp @ e
        w_, c_, r_, u_ = (torch.as_tensor(np.asarray(v, np.float64)) for v in (w, c, r, u))
        g1 = a * (w_ - theta * c_); g2 = g1 - T * c_
        grow.append(dict(mlp=MLP.format(layer), gate=torch.stack([g1, g2]).to(dtype), up=torch.stack([u_, u_]).to(dtype),
                         down=torch.stack([r_ / T, -r_ / T], 1).to(dtype)))
    return {"deltas": {}, "grow": grow, "notes": f"plan_affine layer={layer}"}
