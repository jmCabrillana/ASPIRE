"""CPU tests for circuits_core: AND-gate arithmetic, P-controller linearity, exact off, apply/undo on a toy SwiGLU MLP."""
import sys, numpy as np, torch, torch.nn as nn
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'library' / 'weights')]
import circuits_core as cc
import apply as ap

def toy(n=400, d=32, seed=0):
    rng = np.random.default_rng(seed); N = rng.standard_normal((n, d)); N[:, 0] = 1.0   # dim 0 = constant channel
    return N

def test_and_gate_exact():
    N = toy(); c = np.eye(32)[0]; A = (N[:, 1] > 0).astype(float); B = (N[:, 2] > 0).astype(float)
    # perfect indicators: rows that read A, B exactly are not linear; use linear stand-ins with known on/off values
    N[:, 3] = A; N[:, 4] = B
    iA, iB = np.eye(32)[3], np.eye(32)[4]; g = cc.and_gate([iA, iB], c, a=20)
    gv = N @ g; on = (A * B) > 0
    assert gv[on].min() >= 10 - 1e-9 and gv[~on].max() <= -10 + 1e-9

def test_p_control_linear_and_off():
    N = toy(); c = np.eye(32)[0]; x = N[:, 5]; on = N[:, 6] > 0.5; N[:, 7] = on.astype(float)
    g = cc.and_gate([np.eye(32)[7]], c, a=24)            # +12 on, -12 off
    u = cc.p_control(target=0.3, read=np.eye(32)[5], c=c, K=2.0); d = np.zeros(10); d[2] = 1.0
    G, U, D = cc.ramp_pair(g, u, d, c, T=4.0); out = cc.unit_out(N, G, U, D)[:, 2]
    np.testing.assert_allclose(out[on], 2.0 * (0.3 - x[on]), atol=2e-3 * (1 + np.abs(x[on])).max())
    assert np.abs(out[~on]).max() < 1e-4 * np.abs(u @ N.T).max() + 1e-3

def test_apply_undo_toy_mlp():
    class MLPm(nn.Module):
        def __init__(s):
            super().__init__(); s.gate_proj = nn.Linear(32, 64, bias=False); s.up_proj = nn.Linear(32, 64, bias=False); s.down_proj = nn.Linear(64, 32, bias=False)
        def forward(s, x): return s.down_proj(nn.functional.silu(s.gate_proj(x)) * s.up_proj(x))
    class P(nn.Module):
        def __init__(s): super().__init__(); s.mlp = MLPm()
    torch.manual_seed(0); p = P(); x = torch.tensor(toy(50), dtype=torch.float32); y0 = p.mlp(x).detach().clone()
    c = np.eye(32)[0]; g = cc.and_gate([np.eye(32)[1]], c, a=24); u = cc.p_control(0.0, -np.eye(32)[2], c, 1.0)
    G, U, D = cc.ramp_pair(g, u, np.eye(32)[3], c)
    e = {"deltas": {}, "grow": [dict(mlp="mlp", gate=torch.tensor(G, dtype=torch.float32), up=torch.tensor(U, dtype=torch.float32),
                                     down=torch.tensor(D, dtype=torch.float32))], "notes": "t"}
    path = Path('/tmp/_cc_test.pt'); cc.save(e, path); undo = ap.apply_module(p, path)
    y1 = p.mlp(x).detach(); expect = torch.tensor(cc.unit_out(x.numpy(), G, U, D), dtype=torch.float32)
    torch.testing.assert_close(y1 - y0, expect, atol=1e-4, rtol=1e-3)
    undo(); torch.testing.assert_close(p.mlp(x).detach(), y0)


def test_prims_gated_p_synthetic():
    import circuits_prims as cp
    rng = np.random.default_rng(1); n, S, d = 300, 10, 24
    X = rng.standard_normal((n, S, d)) * .01; X[..., 0] = 1.0                      # constant channel
    cond = rng.random(n) > .6; X[:, :, 1] += cond[:, None] * 1.0                   # condition feature
    X[:, 9, 2] += 1.0                                                              # last-step feature
    y = rng.uniform(0, 1, n); X[:, :, 3] += y[:, None]                             # readable variable
    prot = ~cond & (rng.random(n) > .5)
    J = np.zeros((7, d)); J[2, 5] = 1.0; J[np.arange(7) != 2, 6 + np.arange(6)] = 1.0
    e, rep = cp.gated_p(X, cond, prot, y, axis=2, setpoint=.5, K=2.0, J=J)
    G = e['grow'][0]; out = cc.unit_out(X[:, 9], G['gate'].double().numpy(), G['up'].double().numpy(), G['down'].double().numpy()) @ J.T
    assert rep['on_rate'] > .9 and rep['off_leak'] < .02, rep
    np.testing.assert_allclose(out[cond, 2], 2 * (.5 - y[cond]), atol=.08)
    assert np.abs(out[~cond]).max() < .02 and np.abs(out[cond][:, [0, 1, 3, 4, 5, 6]]).max() < 1e-6

if __name__ == '__main__':
    for f in [test_and_gate_exact, test_p_control_linear_and_off, test_apply_undo_toy_mlp, test_prims_gated_p_synthetic]: f(); print('ok', f.__name__)
