"""CPU unit test for lesion primitives: shapes, null parameter = no change, exact undo through apply.py."""
import io, sys, unittest, torch, torch.nn as nn
sys.path.insert(0, '.'); sys.path.insert(0, 'library')
from weightlib.primitives import lesion_core as L

def _mod(path, leaf):
    root = nn.Module(); cur = root; parts = path.split('.')
    for p in parts[:-1]:
        nxt = nn.Module(); cur.add_module(p, nxt); cur = nxt
    cur.add_module(parts[-1], leaf); return root

class Tiny(nn.Module):
    def __init__(s):
        super().__init__()
        s.model = nn.Module(); s.model.vlm_with_expert = nn.Module(); v = s.model.vlm_with_expert
        v.vlm = nn.Module(); v.vlm.model = nn.Module(); v.vlm.model.text_model = nn.Module()
        v.vlm.model.text_model.layers = nn.ModuleList([self_layer(960, 2560) for _ in range(16)])
        v.lm_expert = nn.Module(); v.lm_expert.layers = nn.ModuleList([self_layer(720, 2048) for _ in range(16)])

def self_layer(d, w):
    l = nn.Module(); l.mlp = nn.Module(); l.mlp.down_proj = nn.Linear(w, d, bias=False)
    l.mlp.gate_proj = nn.Linear(d, w, bias=False); l.mlp.up_proj = nn.Linear(d, w, bias=False)
    l.self_attn = nn.Module(); l.self_attn.o_proj = nn.Linear(960, d, bias=False); return l

def _unused(d, w):
    l = nn.Module(); l.mlp = nn.Module(); l.mlp.down_proj = nn.Linear(w, d, bias=False)
    l.self_attn = nn.Module(); l.self_attn.o_proj = nn.Linear(960, d, bias=False); return l

class T(unittest.TestCase):
    def setUp(s):
        torch.manual_seed(0); s.m = Tiny().requires_grad_(False)
        s.snap = {k: v.clone() for k, v in s.m.state_dict().items()}
    def roundtrip(s, patch):
        from library.weights import apply as A
        f = io.BytesIO(); torch.save(patch, f); f.seek(0)
        undo = A.apply_module(s.m, f); changed = any(not torch.equal(v, s.snap[k]) for k, v in s.m.state_dict().items())
        undo(); same = all(torch.equal(v, s.snap[k]) for k, v in s.m.state_dict().items()); return changed, same
    def test_null(s):
        p = L.scale_units(s.m, [3*2560+962, 40960+587], 1.0); s.assertEqual(p['deltas'], {})
        p = L.scale_heads(s.m, [5, 300], 1.0); s.assertEqual(p['deltas'], {})
    def test_lesion_exact(s):
        ids = [3*2560+962, 40960+587, 40960+2048*5+7]
        p = L.lesion_set(s.m, ids, 0.0); s.assertEqual(len(p['deltas']), 3)
        w = s.m.model.vlm_with_expert.vlm.model.text_model.layers[3].mlp.down_proj.weight
        d = p['deltas']['model.vlm_with_expert.vlm.model.text_model.layers.3.mlp.down_proj.weight']
        s.assertTrue(torch.equal(w[:, 962] + d[:, 962], torch.zeros(960)))
        s.assertEqual(int((d.abs().sum(0) > 0).sum()), 1)
        changed, same = s.roundtrip(p); s.assertTrue(changed); s.assertTrue(same)
    def test_heads_and_gain(s):
        p = L.build(s.m, sites=[100], gain=2.0, heads=[16*15+3], head_gain=0.0)
        changed, same = s.roundtrip(p); s.assertTrue(changed and same)
        d = p['deltas']['model.vlm_with_expert.lm_expert.layers.0.self_attn.o_proj.weight']
        s.assertEqual(int((d.abs().sum(0) > 0).sum()), 64)
    def test_rand_norm(s):
        a = L.scale_units(s.m, [962], 0.0); b = L.random_direction_like(s.m, [962], 0.0)
        k = next(iter(a['deltas'])); s.assertAlmostEqual(float(a['deltas'][k].norm()), float(b['deltas'][k].norm()), places=4)



class TSink(unittest.TestCase):
    def test_sink(self):
        from weightlib.primitives import lesion_sink as S
        torch.manual_seed(1); m = Tiny().requires_grad_(False)
        snap = {k: v.clone() for k, v in m.state_dict().items()}
        H = torch.randn(4, 30, 960); H[:, [5, 9]] += 3 * torch.randn(960)  # distinctive tokens
        self.assertEqual(S.build(m, H, [5, 9], dose=0.0)['grow'], [])
        p = S.build(m, H, [5, 9])
        g = p['grow'][0]; self.assertEqual(tuple(g['gate'].shape), (1, 960)); self.assertEqual(tuple(g['down'].shape), (960, 1))
        act = S.activation(p, H); self.assertAlmostEqual(float(act[:, [5, 9]].mean()), 300, delta=60)
        self.assertLess(float(act[:, [0, 1, 2]].abs().mean()), 30)
        from library.weights import apply as A
        f = io.BytesIO(); torch.save(p, f); f.seek(0); undo = A.apply_module(m, f)
        self.assertEqual(m.model.vlm_with_expert.vlm.model.text_model.layers[3].mlp.down_proj.weight.shape[1], 2561)
        undo(); self.assertTrue(all(torch.equal(v, snap[k]) for k, v in m.state_dict().items()))
        self.assertEqual(m.model.vlm_with_expert.vlm.model.text_model.layers[3].mlp.down_proj.weight.shape[1], 2560)


if __name__ == '__main__':
    unittest.main()
