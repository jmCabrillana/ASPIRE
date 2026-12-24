"""clock lens · primitive `gated_clock(delta, gate)`: a PHASE-GATED query_clock built from appended SwiGLU units.

query_clock edits W_q -> R(d) W_q at the expert's odd (cross-attention) layers; a static weight cannot depend on the phase.
Here the weights of q_proj are untouched; instead the RESIDUAL entering odd layer m receives
        u_m = g(z) * A_m z_{m-1}          (appended units in the MLP of layer m-1, z = that MLP's normalized input)
chosen so that  W_q n_m(h + u) ~ R(d) W_q n_m(h)  when g = 1:
        first order: W_q (w_m * u) / rms(h) = (R(d)-I) W_q n_m(h)   =>   u = P_m h,  P_m = diag(w_m)^-1 pinv(W_q) (R(d)-I) W_q diag(w_m)
(closed form from weights; W_q is 960x720 and injective). P_m h_m is not available at layer m-1, so A_m is the ridge map z_{m-1} -> P_m h_m
on offline frozen activations (FITTED, labelled), truncated to `rank` SVD components.
Gate g: clipped ramp (silu(s) - silu(s - T)) / T of s = a (r.z - theta c.z): r = ridge phase reader at layer m-1 (FITTED: 1 for the `on`
phases, 0 for the others), c = constant reader (c.z ~ 1). Each rank component k = 2 units: gate rows (s, s - T c), up rows v_k, down cols
(+-) s_k u_k / T.  gate=None -> always on (ungated units: reproduces query_clock by units, the reference).
Controls: ctrl='rand' replaces A_m by a Gaussian matrix of the same Frobenius norm and rank (same gate); delta<0 is the opposite sign.
Null parameter: delta=0 -> no units.
Activations bundle (`acts`, npz): z{m} [N,S,T,720] MLP input of layer m-1, h{m} [N,S,T,720] residual input of layer m, phase [N]
(lens_clock/jobs/job1.py writes it from frozen development episodes 0-2)."""
import numpy as np, torch
from weightlib.primitives import route_query_clock as qc
EXP = "model.vlm_with_expert.lm_expert.layers.{}"

def rot(d, pairs=None):
    half = 32; ts = qc.BASE ** ((2.0 / 64) * np.arange(half)); ang = float(d) / ts
    if pairs is not None: ang = np.where(np.asarray(pairs, bool), ang, 0.0)
    c, s = np.cos(ang), np.sin(ang); i = np.arange(half); blk = np.zeros((64, 64))
    blk[i, i] = c; blk[i + half, i + half] = c; blk[i, i + half] = -s; blk[i + half, i] = s
    return np.kron(np.eye(15), blk)

def P_matrix(Wq, w, d, pairs=None, mu=0.0, heads=None):
    """720x720 residual map u = P h with W_q n(h+u) ~ R(d) W_q n(h) to first order: P = argmin |A P - (R-I) A|^2 + mu tr(A'A)/720 |P|^2,
    A = W_q diag(w). mu = 0: least squares in q space (unique: A is injective); mu > 0 trades fidelity for a smaller write |u|.
    heads: rotate only these query heads (others' target dq = 0)."""
    A = np.asarray(Wq, np.float64) * np.asarray(w, np.float64)[None]
    Rm = rot(d, pairs) - np.eye(960)
    if heads is not None:
        m = np.zeros(960); [m.__setitem__(slice(h * 64, h * 64 + 64), 1) for h in heads]; Rm = Rm * m[:, None]
    G = A.T @ A; G = G + mu * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    return np.linalg.solve(G, A.T @ Rm @ A)

def ridge(X, Y, lam):
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
    G = X.T @ X; G += lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    return np.linalg.solve(G, X.T @ Y)

def _flat(a, steps):
    a = a[:, list(steps)] if steps is not None else a
    return a.reshape(-1, a.shape[-1]).astype(np.float64)

def readers(acts, m, on, steps, lam=1e-2):
    """FITTED per-token readers at layer m-1: phase reader r (1 on `on` phases, 0 else) and constant reader c (1)."""
    Z = acts[f'z{m}']; N, S, T, _ = Z.shape; X = _flat(Z, steps); ns = (len(steps) if steps is not None else S) * T
    lab = np.repeat(np.isin(acts['phase'], on).astype(np.float64), ns)
    r = ridge(X, lab, lam); c = ridge(X, np.ones(len(X)), lam)
    return r, c, X @ r, X @ c, lab

def build(model, delta=10.0, layers=(5,), gate=('reach', 'transport'), acts="lens_clock/out/cap_fit.npz",
          rank=96, lam=1e-3, pairs=tuple(range(4, 16)), mu=1.0, heads=None, steps=None, T=4.0, off_q=0.9, on_q=0.5, ctrl="edit", seed=0,
          dtype=torch.float32):
    if delta == 0: return {"deltas": {}, "grow": [], "notes": "gated_clock null (delta=0): no units"}
    A_ = dict(np.load(acts)) if isinstance(acts, str) else acts
    params = dict(model.named_parameters()) if model is not None else None
    grow, info = [], {}
    for m in layers:
        Wq = params[qc.qname(m)].detach().double().cpu().numpy()
        w = params[EXP.format(m) + ".input_layernorm.weight"].detach().double().cpu().numpy()
        pm = None if pairs is None else np.isin(np.arange(32), pairs)
        P = P_matrix(Wq, w, delta, pm, mu, heads)
        Z = _flat(A_[f'z{m}'], steps); H = _flat(A_[f'h{m}'], steps)
        Y = H @ P.T                                             # target u per token
        A = ridge(Z, Y, lam).T                                  # u ~ A z
        r2 = 1 - ((Z @ A.T - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
        U, s, Vt = np.linalg.svd(A, full_matrices=False); k = min(rank, len(s))
        U, s, Vt = U[:, :k], s[:k], Vt[:k]
        if ctrl == "rand":
            g = np.random.default_rng(seed + m); Ar = g.standard_normal(A.shape); Ar *= np.linalg.norm(U * s @ Vt) / np.linalg.norm(Ar)
            U, s, Vt = np.linalg.svd(Ar, full_matrices=False); U, s, Vt = U[:, :k], s[:k], Vt[:k]
        if gate is None:
            r, c, sr, sc, lab = readers(A_, m, (), steps)    # only c is used: always on
            a = T + 6; theta = -1.0; G1 = np.tile(a * c, (k, 1))
        else:
            r, c, sr, sc, lab = readers(A_, m, gate, steps)
            theta = np.quantile(sr[lab == 0], off_q); onv = np.quantile(sr[lab == 1], on_q)
            a = (T + 6) / max(1e-3, onv - theta); G1 = np.tile(a * (r - theta * c), (k, 1))
            info[m] = dict(theta=float(theta), on=float(onv), off_frac_on=float(((sr[lab == 0] - theta) > 0).mean()), on_frac=float(((sr[lab == 1] - theta) * a > T).mean()))
        G2 = G1 - T * c[None]
        gate_rows = np.concatenate([G1, G2]); up_rows = np.concatenate([Vt * s[:, None], Vt * s[:, None]])
        down = np.concatenate([U / T, -U / T], 1)
        grow.append(dict(mlp=EXP.format(m - 1) + ".mlp", gate=torch.as_tensor(gate_rows, dtype=dtype), up=torch.as_tensor(up_rows, dtype=dtype),
                         down=torch.as_tensor(down, dtype=dtype)))
        info.setdefault(m, {})['r2'] = float(r2)
    return {"deltas": {}, "grow": grow, "info": info,
            "notes": f"clock.gated_clock delta={delta} layers={list(layers)} gate={gate} rank={rank} ctrl={ctrl}"}

def save(edit, path):
    torch.save({"deltas": edit["deltas"], "grow": edit["grow"], "notes": edit["notes"]}, path)
