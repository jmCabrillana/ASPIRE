"""CPU unit tests and optional full SmolVLA integration suite."""

from __future__ import annotations
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from torch import nn
from . import kernel as k
from .eval import features, knobs
from .schema import Entry, PRIMITIVES


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.attn = nn.Module()
        self.attn.head_dim = 2
        for module, spec in [
            (self.mlp, dict(gate=(8, 16), up=(8, 16), down=(16, 8))),
            (self.attn, dict(q=(8, 8), k=(8, 4), v=(8, 4), o=(8, 8))),
        ]:
            for name, shape in spec.items():
                setattr(module, name + "_proj", nn.Linear(*shape, bias=False))
        self.out = nn.Linear(8, 7)

    def forward(self, x):
        a, m = self.attn, self.mlp
        x = x + a.o_proj(
            a.q_proj(x) * (a.k_proj(x) + a.v_proj(x)).repeat_interleave(2, -1)
        )
        return self.out(
            x + m.down_proj(torch.nn.functional.silu(m.gate_proj(x)) * m.up_proj(x))
        )


class Edits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(83)
        if os.getenv("WEIGHTLIB_GPU_TEST"):
            from .pilot import pilot_items
            from .eval import Evaluator
            from .attribute import site

            ev = Evaluator()
            batch = pilot_items()[:4]
            cls.m = ev.core.pol
            cls.mlp, cls.attn = site(ev.core, 20), site(ev.core, 20, "self_attn")
            cls.run_actions = staticmethod(lambda: ev.run(batch))
        else:
            cls.m = Toy().eval()
            x = torch.randn(4, 50, 8)
            cls.mlp, cls.attn = "mlp", "attn"
            cls.run_actions = staticmethod(lambda: cls.m(x).detach().numpy())
        cls.base = k.fingerprint(cls.m)
        cls.a = cls.run_actions()
        cls.name = cls.mlp + ".down_proj.weight"
        cls.w = k.slice(cls.m, cls.name).float().cpu()

    def check_patch(self, edit, null):
        restore = k.apply(self.m, edit, base=self.base)
        try:
            self.assertNotEqual(k.fingerprint(self.m), self.base)
        finally:
            k.undo(restore)
        self.assertEqual(k.fingerprint(self.m), self.base)
        with k.applied(self.m, null):
            error = float(abs(self.run_actions() - self.a).max())
        print(self._testMethodName, "max abs null", error, flush=True)
        self.assertLess(error, 0.01)
        self.assertEqual(k.fingerprint(self.m), self.base)

    def test_subtract_direction(self):
        d = self.w[:, 0]

        def make(alpha):
            return k.subtract_direction(self.m, self.name, [0, 1], d, alpha)

        p = make(1)
        self.assertLess(
            float((d @ (self.w + p["deltas"][self.name])[:, :2]).abs().max()), 1e-4
        )
        self.check_patch(p, make(0))

    def test_redirect_key(self):
        K = torch.eye(self.w.shape[1], 2)
        V = self.w[:, :2]
        p = k.redirect_key(self.m, self.name, K, -V)
        torch.testing.assert_close((self.w + p["deltas"][self.name]) @ K, -V)
        self.check_patch(p, k.redirect_key(self.m, self.name, K[:, 0], V[:, 0]))

    def test_scale_units(self):
        def make(g):
            return k.scale_units(self.m, self.mlp, [1, 3], g)

        self.check_patch(make(0), make(1))

    def test_append_swiglu(self):
        q = self.w[:, :2].T
        self.check_patch(
            k.append_swiglu(self.mlp, q, q, q.T),
            k.append_swiglu(self.mlp, q, q, q.T * 0),
        )

    def test_rewire_head(self):
        m = self.m.get_submodule(self.attn)
        d = m.head_dim
        blocks = dict(
            Q=m.q_proj.weight[d : 2 * d],
            K=m.k_proj.weight[:d],
            V=m.v_proj.weight[:d],
            O=m.o_proj.weight[:, d : 2 * d],
        )

        def make(s):
            return k.rewire_head(
                self.m, self.attn, 1, **{n: x * s for n, x in blocks.items()}
            )

        p = make(0)
        with self.assertRaises(ValueError):
            k.merge_delta(p, k.rewire_head(self.m, self.attn, 0, K=blocks["K"] * 0))
        self.check_patch(p, make(1))

    def test_merge_delta(self):
        def make(g):
            return k.merge_delta(
                *(k.scale_units(self.m, self.mlp, [i], g) for i in (1, 3))
            )

        self.check_patch(make(-1), make(1))

    def test_features(self):
        np.testing.assert_allclose(
            features(self.a),
            [[knobs.features(x)[k] for k in knobs.E42] for x in self.a],
            atol=1e-5,
        )

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory(dir=".") as d:
            path = Path(d) / "patch.pt"
            patch = k.scale_units(self.m, self.mlp, [1], 0)
            k.export(patch, path)
            with k.applied(self.m, path):
                self.assertFalse(
                    k.slice(self.m, self.name, slice(None), 1).count_nonzero()
                )
            self.assertEqual(k.fingerprint(self.m), self.base)
            e = Entry("drop", self.base, self.name, "scale_units", str(path), [1])
            e.save(path.with_suffix(".json"))
            self.assertEqual(e, Entry.load(path.with_suffix(".json")))
            self.assertTrue(all(hasattr(k, p) for p in PRIMITIVES))
            with self.assertRaises(ValueError):
                k.apply(self.m, patch, base="bad")

    def test_diff(self):
        import copy

        b = Toy()
        m = copy.deepcopy(b)
        x = torch.ones(1, 8)
        k.apply(
            m,
            k.merge_delta(
                k.scale_units(b, "mlp", [0], 0), k.append_swiglu("mlp", x, x, x.T)
            ),
        )
        with k.applied(b, k.diff(b, m)):
            self.assertEqual(k.fingerprint(b), k.fingerprint(m))


if __name__ == "__main__":
    unittest.main()
