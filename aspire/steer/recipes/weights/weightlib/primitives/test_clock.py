"""CPU tests for clock_gated (synthetic tiny model + synthetic activations): shapes, null parameter, exact undo via apply.py,
first-order identity W_q n(h + P h) = R W_q n(h) (exact when (R-I)W_q n(h) lies in range W_q), ramp on/off arithmetic."""
import sys, numpy as np, torch, tempfile, os
sys.path[:0] = ['.']
from weightlib.primitives import clock_gated as cg
from recipes.weights import apply as AP

class MLP(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.gate_proj = torch.nn.Linear(720, 64, bias=False); s.up_proj = torch.nn.Linear(720, 64, bias=False); s.down_proj = torch.nn.Linear(64, 720, bias=False)
    def forward(s, x): return s.down_proj(torch.nn.functional.silu(s.gate_proj(x)) * s.up_proj(x))

def fake():
    root = torch.nn.Module(); vwe = torch.nn.Module(); ex = torch.nn.Module(); ex.layers = torch.nn.ModuleList()
    for i in range(6):
        L = torch.nn.Module(); L.mlp = MLP(); L.self_attn = torch.nn.Module(); L.self_attn.q_proj = torch.nn.Linear(720, 960, bias=False)
        L.input_layernorm = torch.nn.Module(); L.input_layernorm.weight = torch.nn.Parameter(1 + .1 * torch.rand(720)); ex.layers.append(L)
    vwe.lm_expert = ex; m = torch.nn.Module(); m.vlm_with_expert = vwe; root.model = m; return root

def acts(N=40):
    g = np.random.default_rng(0); out = {'phase': np.array(['reach', 'grasp'] * (N // 2))}
    for m in (3, 5):
        Z = g.standard_normal((N, 2, 5, 720)); Z[..., 0] = 3.0; Z[:, :, :, 1] = np.where(out['phase'] == 'reach', 2., -2.)[:, None, None]
        out[f'z{m}'] = Z; out[f'h{m}'] = Z * 2.0 + .01 * g.standard_normal(Z.shape)
    return out

def test_all():
    torch.manual_seed(0); M = fake(); A = acts()
    assert cg.build(M, 0, layers=(3, 5), acts=A)["grow"] == []
    # first-order identity on a random vector
    Wq = M.model.vlm_with_expert.lm_expert.layers[3].self_attn.q_proj.weight.detach().double().numpy(); w = M.model.vlm_with_expert.lm_expert.layers[3].input_layernorm.weight.detach().double().numpy()
    P = cg.P_matrix(Wq, w, .01); h = np.random.default_rng(1).standard_normal(720)
    n = lambda x: w * x / np.sqrt((x ** 2).mean()); dq = Wq @ n(h + P @ h) - Wq @ n(h); tgt = cg.rot(.01) @ Wq @ n(h) - Wq @ n(h)
    proj = Wq @ np.linalg.lstsq(Wq, tgt, rcond=None)[0]          # reachable part: the projection of the rotation onto range(W_q)
    assert np.linalg.norm(dq - proj) / np.linalg.norm(proj) < .05, 'first-order identity (range part)'
    e = cg.build(M, 3, layers=(3, 5), acts=A, rank=8)
    assert len(e["grow"]) == 2 and e["grow"][0]["gate"].shape == (16, 720) and e["grow"][0]["down"].shape == (720, 16)
    assert e["grow"][0]["mlp"].endswith("layers.2.mlp")
    p = os.path.join(tempfile.mkdtemp(), 'e.pt'); cg.save(e, p)
    x = torch.randn(4, 720); mlp = M.model.vlm_with_expert.lm_expert.layers[2].mlp; y0 = mlp(x).detach().clone()
    undo = AP.apply_module(M, p); y1 = M.model.vlm_with_expert.lm_expert.layers[2].mlp(x).detach(); undo()
    assert torch.equal(M.model.vlm_with_expert.lm_expert.layers[2].mlp(x).detach(), y0) and not torch.equal(y1, y0)
    # ramp: on-phase tokens get ~full map, off-phase ~0
    g = e["grow"][1]; Z = torch.as_tensor(A['z5'][:, 0].reshape(-1, 720), dtype=torch.float32)
    out = (torch.nn.functional.silu(Z @ g["gate"].T) * (Z @ g["up"].T)) @ g["down"].T
    ph = np.repeat(A['phase'], 5); on = out[ph == 'reach'].norm(dim=1).mean(); off = out[ph == 'grasp'].norm(dim=1).mean()
    assert off < .05 * on, (on, off)
    print('test_clock OK', float(on), float(off))

if __name__ == '__main__': test_all()

def test_speed():
    """clock_speed: null -> no units; 2 units per axis in expert L4 MLP; exact undo; gate off -> ~0 output, on -> alpha-scaled plan write."""
    from weightlib.primitives import clock_speed as cs
    assert cs.build(alpha=0)["grow"] == []
    e = cs.build(alpha=.6, gate=('reach', 'transport'))
    assert len(e["grow"]) == 3 and all(g["gate"].shape == (2, 720) and g["down"].shape == (720, 2) for g in e["grow"])
    assert all(g["mlp"].endswith("layers.4.mlp") for g in e["grow"])
    A = np.load('lens_clock/out/cap_ev.npz'); Z = torch.as_tensor(A['z5'][:, 9].reshape(-1, 720), dtype=torch.float32)
    ph = np.repeat(A['phase'], 10); g = e["grow"][0]
    gate = torch.nn.functional.silu(Z @ g["gate"].T); ramp = (gate[:, 0] - gate[:, 1]).numpy() / 4
    on, off = ramp[np.isin(ph, ('reach', 'transport'))].mean(), ramp[~np.isin(ph, ('reach', 'transport'))].mean()
    assert on > 2 * off, (on, off)
    M = fake(); M.model.vlm_with_expert.lm_expert.layers.append(M.model.vlm_with_expert.lm_expert.layers[0])
    p = os.path.join(tempfile.mkdtemp(), 's.pt'); torch.save({"deltas": {}, "grow": e["grow"], "notes": e["notes"]}, p)
    x = torch.randn(3, 720); mlp = M.model.vlm_with_expert.lm_expert.layers[4].mlp; y0 = mlp(x).detach().clone()
    undo = AP.apply_module(M, p); undo(); assert torch.equal(M.model.vlm_with_expert.lm_expert.layers[4].mlp(x).detach(), y0)
    print('test_speed OK  ramp on %.2f off %.2f (held-out frames, step 9)' % (on, off))

if __name__ == '__main__': test_speed()

def test_shift():
    """clock_shift: null -> no units; 2 units per axis at L0 (ungated) / L4 (gated); exact undo; ramp on/off on held-out frames."""
    from weightlib.primitives import clock_shift as sh
    assert sh.build(L=0)["grow"] == []
    e0 = sh.build(L=3, layer=0); e4 = sh.build(L=6, layer=4, gate=('reach', 'transport'))
    assert len(e0["grow"]) == 3 and e0["grow"][0]["mlp"].endswith("layers.0.mlp") and e4["grow"][0]["mlp"].endswith("layers.4.mlp")
    A = np.load('lens_clock/out/cap_ev.npz'); ph = np.repeat(A['phase'], 10); g = e4["grow"][0]
    Z9 = torch.as_tensor(A['z5'][:, 9].reshape(-1, 720), dtype=torch.float32); Z0 = torch.as_tensor(A['z5'][:, 0].reshape(-1, 720), dtype=torch.float32)
    out9 = ((torch.nn.functional.silu(Z9 @ g["gate"].T) * (Z9 @ g["up"].T)) @ g["down"].T).norm(dim=1).numpy()
    out0 = ((torch.nn.functional.silu(Z0 @ g["gate"].T) * (Z0 @ g["up"].T)) @ g["down"].T).norm(dim=1).numpy()
    on = np.isin(ph, ('reach', 'transport'))
    assert out9[on].mean() > 1.5 * out9[~on].mean() and out0.mean() < .5 * out9[on].mean(), (out9[on].mean(), out9[~on].mean(), out0.mean())
    M = fake(); p = os.path.join(tempfile.mkdtemp(), 'h.pt'); torch.save({"deltas": {}, "grow": e0["grow"], "notes": e0["notes"]}, p)
    x = torch.randn(3, 720); mlp = M.model.vlm_with_expert.lm_expert.layers[0].mlp; y0 = mlp(x).detach().clone()
    undo = AP.apply_module(M, p); undo(); assert torch.equal(M.model.vlm_with_expert.lm_expert.layers[0].mlp(x).detach(), y0)
    print('test_shift OK  |write| step9 on %.3f off %.3f, step0 %.3f' % (out9[on].mean(), out9[~on].mean(), out0.mean()))

if __name__ == '__main__': test_shift()
