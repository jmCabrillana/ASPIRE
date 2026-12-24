"""circuits_core (lens_circuits): hand-built gated controllers as appended bias-free SwiGLU units in the action expert.

A unit computes silu(g.n) * (u.n) * d for the normalized MLP input n. Building blocks (all closed form given reader rows):
  reader(X, y)                  ridge row w with w.n ~ y  (FITTED: labels from proprio / recorded actions, never sim internals)
  indicator(w, lo, hi)          affine-rescale a reader so off-frames -> 0, on-frames -> 1, using the constant row c (c.n ~ 1)
  and_gate(inds, c, a)          g = a * (sum_i I_i - (k - 1/2)) : exact AND for k indicators each within +-1/(2k) of 0/1
  ramp_pair(g, u, d, c, T)      2 units: [silu(g) - silu(g - T c)] / T * (u.n) * d  -> clip(g,0,T)/T * (u.n) * d
  p_control(g, target, read, K) up = K * (target * c - read)  => writes K*(target - x) along d when the gate is on (P controller)
Edits are dicts {"deltas": {}, "grow": [...], "notes": str} (library/weights/apply.py format)."""
import numpy as np, torch
MLP = "model.vlm_with_expert.lm_expert.layers.{}.mlp"

def silu(x): return x / (1 + np.exp(-x))

def reader(X, y, lam=1e-2):
    """ridge row (no intercept: X should contain the constant direction implicitly, c.n ~ 1)."""
    y = np.asarray(y, np.float64); d = X.shape[1]; XtX = np.zeros((d, d)); Xty = np.zeros(d)
    for i in range(0, len(X), 20000):                       # chunked: bounded memory for per-token banks
        x = np.asarray(X[i:i + 20000], np.float64); XtX += x.T @ x; Xty += x.T @ y[i:i + 20000]
    A = XtX + lam * len(X) * np.eye(d) * np.trace(XtX) / len(X) / d
    return np.linalg.solve(A, Xty)

def const_row(X, lam=1e-3):
    """c with c.n ~ 1 on all frames (bias substitute)."""
    return reader(X, np.ones(len(X)), lam)

def indicator(w, c, lo, hi):
    """row whose value is 0 at reader value lo and 1 at hi: (w - lo c) / (hi - lo)."""
    return (np.asarray(w) - lo * np.asarray(c)) / (hi - lo)

def and_gate(inds, c, a):
    k = len(inds); return a * (np.sum(inds, 0) - (k - 0.5) * np.asarray(c))

def ramp_pair(g, u, d, c, T=4.0):
    g = np.asarray(g, np.float64); c = np.asarray(c, np.float64)
    G = np.stack([g, g - T * c]); U = np.stack([u, u]); D = np.stack([np.asarray(d) / T, -np.asarray(d) / T], 1)
    return G, U, D

def p_control(target, read, c, K):
    """up row: K * (target * c.n - read.n)."""
    return K * (target * np.asarray(c) - np.asarray(read))

def ramp_value(gval, cval=1.0, T=4.0):
    return (silu(gval) - silu(gval - T * cval)) / T

def edit(layer, units, notes, dtype=torch.float32):
    """units: list of (G, U, D) blocks at the same layer -> one grow entry."""
    G = np.concatenate([u[0] for u in units]); U = np.concatenate([u[1] for u in units]); D = np.concatenate([u[2] for u in units], 1)
    t = lambda a: torch.as_tensor(np.asarray(a, np.float64)).to(dtype)
    return {"deltas": {}, "grow": [dict(mlp=MLP.format(layer), gate=t(G), up=t(U), down=t(D))], "notes": notes}

def merge(*edits):
    return {"deltas": {}, "grow": sum([e["grow"] for e in edits], []), "notes": " + ".join(e["notes"] for e in edits)}

def unit_out(N, G, U, D):
    """offline evaluation of appended units on normalized inputs N (n_frames, in): returns (n_frames, out)."""
    N = np.asarray(N, np.float64); return (silu(N @ G.T) * (N @ U.T)) @ D.T

def save(e, path):
    torch.save({"deltas": e["deltas"], "grow": e["grow"], "notes": e["notes"]}, path)

def write_column(J, axis, per_token):
    """min-norm residual write moving planned action dim `axis` by per_token (command units), other 6 dims held (first order)."""
    e = np.zeros(J.shape[0]); e[axis] = per_token; return np.linalg.pinv(J) @ e

def random_like(v, seed):
    r = np.random.default_rng(seed).standard_normal(np.shape(v)); return r / np.linalg.norm(r) * np.linalg.norm(v)
