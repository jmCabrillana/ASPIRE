"""CPU unit test for dial_core: null gain -> no change, undo through apply.py exact, actuator clip/sign, survival of clipped edits = 0."""
import sys, unittest, tempfile, numpy as np, torch
sys.path[:0] = ['.']
from recipes.weights import apply as AP
from weightlib.primitives import dial_core as D, write_axis as WA
from weightlib.primitives.test_write_axis import fake, calib, H
class T(unittest.TestCase):
    def setUp(s): s.f = tempfile.NamedTemporaryFile(suffix='.npz').name; calib(s.f); s.m = fake(); torch.manual_seed(0)
    def _ck(s, e): p = tempfile.NamedTemporaryFile(suffix='.pt').name; WA.save(e, p); return p
    def test_speed_null_undo(s):
        mlp = s.m.model.vlm_with_expert.lm_expert.layers[0].mlp; x = torch.randn(2, 50, H); y0 = mlp(x).clone()
        e0 = D.speed(None, 1.0, calib=s.f); s.assertEqual(e0['grow'], [])
        e = D.speed(None, 0.5, calib=s.f); s.assertEqual(len(e['grow']), 3); s.assertEqual(tuple(e['grow'][0]['gate'].shape), (2, H))
        before = {k: v.clone() for k, v in s.m.state_dict().items()}
        undo = AP.apply_module(s.m, s._ck(e)); s.assertEqual(s.m.model.vlm_with_expert.lm_expert.layers[0].mlp.gate_proj.weight.shape[0], 38)
        undo(); s.assertTrue(all(torch.equal(before[k], v) for k, v in s.m.state_dict().items()))
        s.assertTrue(torch.equal(s.m.model.vlm_with_expert.lm_expert.layers[0].mlp(x), y0))
    def test_actuator_survival(s):
        b = np.zeros((50, 7)); b[:, 0] = 2.0; b[:, 6] = 1.0
        e = b.copy(); e[:, 0] = 3.0; e[:, 6] = 0.3            # more raw speed above clip, smaller grip magnitude: both erased
        r = D.survival(b, e, 10); s.assertAlmostEqual(float(r['xyz']), 0.0); s.assertEqual(float(r['grip']), 0.0)
        e2 = b.copy(); e2[:, 0] = 0.5; e2[5:, 6] = -1          # below clip + sign flip from token 5: survives
        r2 = D.survival(b, e2, 10); s.assertGreater(float(r2['xyz']), 0.3); s.assertAlmostEqual(float(r2['grip']), 0.5)
        e3 = b.copy(); e3[20:, 6] = -1                         # sign flip only after the executed prefix: erased at n=10, kept at n=50
        s.assertEqual(float(D.survival(b, e3, 10)['grip']), 0.0); s.assertGreater(float(D.survival(b, e3, 50)['grip']), 0.5)
if __name__ == '__main__': unittest.main()
