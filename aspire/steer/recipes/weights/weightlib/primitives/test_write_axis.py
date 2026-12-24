"""CPU unit test for write_axis: shapes, exact undo through apply.py, null amount = no change, ramp gate on/off arithmetic."""
import sys, unittest, tempfile, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path[:0] = ['.']
from recipes.weights import apply as AP
from weightlib.primitives import write_axis as WA
H = 720
class MLP(nn.Module):
    def __init__(s):
        super().__init__(); s.gate_proj = nn.Linear(H, 32, bias=False); s.up_proj = nn.Linear(H, 32, bias=False); s.down_proj = nn.Linear(32, H, bias=False)
    def forward(s, x): return s.down_proj(F.silu(s.gate_proj(x)) * s.up_proj(x))
def fake():
    root = nn.Module(); root.model = nn.Module(); root.model.vlm_with_expert = nn.Module(); root.model.vlm_with_expert.lm_expert = nn.Module()
    root.model.vlm_with_expert.lm_expert.layers = nn.ModuleList([nn.Module() for _ in range(16)])
    for l in root.model.vlm_with_expert.lm_expert.layers: l.mlp = MLP()
    return root
def calib(path):
    rng = np.random.default_rng(0); c = rng.normal(size=H); c /= c @ c; w = rng.normal(size=H)
    d = {}
    for L in (0, 4):
        d[f'L{L}_c'] = c; d[f'L{L}_w9'] = w; d[f'L{L}_w9_range'] = np.array([1., -1.])
        d[f'L{L}_cond_open'] = w; d[f'L{L}_cond_open_range'] = np.array([.5, 0.]); d[f'L{L}_cond_open_onq'] = 1.
        for s in ('s9', 'all'): d[f'J_L{L}_{s}'] = rng.normal(size=(7, H))
        d[f'L{L}_plan'] = rng.normal(size=(H, 7))
    np.savez(path, **d); return c, w
class T(unittest.TestCase):
    def setUp(s):
        s.f = tempfile.NamedTemporaryFile(suffix='.npz').name; s.c, s.w = calib(s.f); s.m = fake(); torch.manual_seed(0)
    def _ck(s, e):
        p = tempfile.NamedTemporaryFile(suffix='.pt').name; WA.save(e, p); return p
    def test_shapes_undo_null(s):
        mlp = s.m.model.vlm_with_expert.lm_expert.layers[4].mlp; x = torch.randn(3, 50, H); y0 = mlp(x).clone()
        before = {k: v.clone() for k, v in s.m.state_dict().items()}
        e = WA.build(None, 'x', 0.03, layer=4, steps='last', calib=s.f); g = e['grow'][0]
        s.assertEqual(tuple(g['gate'].shape), (2, H)); s.assertEqual(tuple(g['up'].shape), (2, H)); s.assertEqual(tuple(g['down'].shape), (H, 2))
        undo = AP.apply_module(s.m, s._ck(e)); s.assertEqual(s.m.model.vlm_with_expert.lm_expert.layers[4].mlp.gate_proj.weight.shape[0], 34)
        undo(); after = s.m.state_dict(); s.assertTrue(all(torch.equal(before[k], after[k]) for k in before))
        s.assertTrue(torch.equal(s.m.model.vlm_with_expert.lm_expert.layers[4].mlp(x), y0))
        e0 = WA.build(None, 'x', 0.0, layer=4, steps='last', calib=s.f); s.assertEqual(e0['grow'], []); undo = AP.apply_module(s.m, s._ck(e0))
        s.assertTrue(torch.equal(s.m.model.vlm_with_expert.lm_expert.layers[4].mlp(x), y0)); undo()
    def test_nonnull_ramp_units_change_output(s):
        c = torch.as_tensor(s.c, dtype=torch.float32); x = (c / (c @ c)).expand(2, 50, H).clone()   # c.n = 1 on every token
        mlp = s.m.model.vlm_with_expert.lm_expert.layers[4].mlp; y0 = mlp(x).clone()
        undo = AP.apply_module(s.m, s._ck(WA.build(None, 'x', 0.03, layer=4, steps='all', calib=s.f)))
        s.assertGreater((s.m.model.vlm_with_expert.lm_expert.layers[4].mlp(x) - y0).abs().max().item(), 1e-4); undo()
    def test_ramp_on_off(s):
        e = WA.build(None, 'y', 0.03, layer=4, steps='last', calib=s.f); g = e['grow'][0]
        r = WA.column(np.load(s.f)['J_L4_s9'], 'y', 0.03)
        def out(n): n = torch.as_tensor(n, dtype=torch.float32); return g['down'] @ (F.silu(g['gate'] @ n) * (g['up'] @ n))
        # on token: w.n = 1, c.n = 1 ; off token: w.n = -1
        A = np.stack([s.w, s.c]); on = np.linalg.lstsq(A, [1., 1.], rcond=None)[0]; off = np.linalg.lstsq(A, [-1., 1.], rcond=None)[0]
        s.assertLess(np.abs(out(on).numpy() - r).max() / np.abs(r).max(), 0.01)
        s.assertLess(np.abs(out(off).numpy()).max() / np.abs(r).max(), 0.005)
    def test_gain_affine_null_and_undo(s):
        mlp = s.m.model.vlm_with_expert.lm_expert.layers[0].mlp; x = torch.randn(2, 50, H); y0 = mlp(x).clone()
        for e in (WA.axis_gain(None, 'x', 0.0, layer=0, calib=s.f), WA.plan_affine(None, np.zeros((7, 7)), np.eye(7)[1] * 0, layer=0, calib=s.f)):
            s.assertEqual(e['grow'], []); undo = AP.apply_module(s.m, s._ck(e))
            s.assertTrue(torch.equal(s.m.model.vlm_with_expert.lm_expert.layers[0].mlp(x), y0)); undo()
        M = np.zeros((7, 7)); M[:2, :2] = [[0, -1], [1, 0]]; e = WA.plan_affine(None, M, layer=0, calib=s.f); s.assertEqual(len(e['grow']), 2)
        undo = AP.apply_module(s.m, s._ck(e)); s.assertEqual(s.m.model.vlm_with_expert.lm_expert.layers[0].mlp.down_proj.weight.shape[1], 36); undo()
        s.assertTrue(torch.equal(s.m.model.vlm_with_expert.lm_expert.layers[0].mlp(x), y0))
if __name__ == '__main__': unittest.main()
