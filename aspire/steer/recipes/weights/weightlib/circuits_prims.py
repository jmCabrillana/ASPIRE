"""circuits_prims (lens_circuits): high-level gated-controller primitives for the compiler.

  fit_gate(X, on, protect, step=9, lam=1e-4)          FITTED gate row over (frame, flow-step) inputs X (n, 10, d): on = frame mask of the
                                                       condition (AND of anything labelled per frame) restricted to flow step `step`;
                                                       protect = frames that must stay exactly off (weighted x5). Returns row, scores.
  gated_p(X, on, protect, read_y, axis, setpoint, K, J, layer=4)
                                                       when(on): command[axis] += K * (setpoint - y), y = FITTED ridge reader of read_y
                                                       (proprio label) on on-frames. 2 appended units (ramp pair), closed-form column.
  gated_write(X, on, protect, axis, amount, J, layer)  when(on): command[axis] += amount (constant, command units per token).
Arithmetic: g = a (r.n - theta c.n), a chosen so the 5th percentile of on-frames sits at T + 6 and theta halfway into the gap;
the report gives on-rate, off leak (> -6), protected max. Labels must come from proprio / recorded actions / task identity, never
simulator internals. Defaults are the values validated on libero_spatial carry-height (lens_circuits/JOURNAL.md)."""
import numpy as np
import circuits_core as cc

def fit_gate(X, on, protect, step=9, lam=1e-4, T=4.0, strict=True, wprot=5.0, pmargin=6.0, amax=300.0):
    n, S, d = X.shape; Xf = X.reshape(-1, d); st = np.tile(np.arange(S), n); fr = np.repeat(np.arange(n), S)
    lab = np.asarray(on)[fr] & (st == step); y = np.where(lab, 1., -1.); w = np.ones(len(y)); w[lab] *= 5; w[np.asarray(protect)[fr]] *= wprot
    sw = np.sqrt(w).astype(Xf.dtype); r = cc.reader(Xf * sw[:, None], y * np.sqrt(w), lam); s = Xf @ r.astype(Xf.dtype)
    hi_off = np.percentile(s[~lab], 99); theta = (np.percentile(s[lab], 5) + hi_off) / 2
    pmax = np.max(s[np.asarray(protect)[fr]]) if np.any(protect) else -np.inf
    med_on = np.percentile(s[lab], 50)
    a = min(amax, (T + 6) / max(1e-6, np.percentile(s[lab], 5) - theta))
    if strict:                                      # protect set exactly off (max at -pmargin; pmargin > 6 leaves room for bf16)
        theta = max(theta, pmax + pmargin / a)
        if med_on - theta < (T + 6) / a:            # re-scale so that at least the median on-token saturates, keep protect margin
            a = min(amax, (T + 6) / max(1e-6, med_on - theta)); theta = max(theta, pmax + pmargin / a)
    c = cc.const_row(Xf); g = a * (r - theta * c)
    gv = Xf @ g; rep = dict(on_rate=float((gv[lab] > T + 6).mean()), off_leak=float((gv[~lab] > -6).mean()),
                            protect_max=float(gv[np.asarray(protect)[fr]].max()) if np.any(protect) else None, a=float(a), theta=float(theta))
    return g, c, rep

def gated_p(X, on, protect, read_y, axis, setpoint, K, J, layer=4, T=4.0, lam_read=1e-3, step=9):
    g, c, rep = fit_gate(X, on, protect, step=step, T=T)
    wy = cc.reader(X[np.asarray(on), step], np.asarray(read_y)[np.asarray(on)], lam_read)
    u = cc.p_control(setpoint, wy, c, K); col = cc.write_column(J, axis, 1.0)
    e = cc.edit(layer, [cc.ramp_pair(g, u, col, c, T)], f'gated_p axis={axis} setpoint={setpoint} K={K} layer={layer} {rep}')
    return e, rep

def gated_write(X, on, protect, axis, amount, J, layer=4, T=4.0, step=9):
    g, c, rep = fit_gate(X, on, protect, step=step, T=T)
    e = cc.edit(layer, [cc.ramp_pair(g, c, cc.write_column(J, axis, amount), c, T)], f'gated_write axis={axis} amount={amount} {rep}')
    return e, rep
