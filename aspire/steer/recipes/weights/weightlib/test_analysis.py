import unittest
import numpy as np
import torch
from .attribute import decompose, locate
from .readers import auc, r2
from .eval import Evaluator
from .dataset import episode
from .design import design


class Analysis(unittest.TestCase):
    def test_segment(self):
        torch.manual_seed(34)
        for n in (148, 198):
            q = torch.randn(2, 50, 15, 4)
            k, v = torch.randn(2, 2, n, 5, 4)
            mask = torch.rand(2, 50, n) > 0.1
            mass, p = decompose(mask, 4, q, k, v, 148)
            w = (
                q.transpose(1, 2) @ k.repeat_interleave(3, 2).permute(0, 2, 3, 1)
            ) * 0.5
            exact = w.masked_fill(~mask[:, None], -torch.inf).softmax(
                -1
            ) @ v.repeat_interleave(3, 2).transpose(1, 2)
            torch.testing.assert_close(p.sum(2), exact.transpose(1, 2))
            torch.testing.assert_close(mass.sum(-1), torch.ones(2, 15))

    def test_boundary(self):
        for i in (-1, 20, 49):
            with self.assertRaises(ValueError):
                episode("test", 0, i)
        self.assertEqual(sum(n for _, _, _, n, _ in design()), 240)
        self.assertEqual(sum(split == "test" for *_, split in design()), 16)
        self.assertEqual(locate(40959), ("vlm", 15, 2559))
        self.assertEqual(locate(73727), ("expert", 15, 2047))

    def test_readers(self):
        x = np.arange(40, dtype=float)[:, None]
        x = np.hstack([x, -x, x * 0])
        tr = np.arange(len(x)) % 2 == 0
        np.testing.assert_allclose(
            auc(x, (x[:, :1] > 20).astype(float), tr, ~tr), [[1, 1, 0.5]]
        )
        np.testing.assert_allclose(r2(x, x[:, :1], tr, ~tr)[0, :2], [1, 1])

    def test_accounting(self):
        from types import SimpleNamespace

        core = SimpleNamespace(
            m=SimpleNamespace(config=SimpleNamespace(num_steps=10)),
            run=lambda items, **k: np.ones((len(items), 50, 7)) * k["seed"],
        )
        ev = Evaluator(core, seed=12, bs=2)
        np.testing.assert_array_equal(ev.paired([0, 1, 2])["delta"], 0)
        self.assertEqual(
            (ev.cost.batches, ev.cost.chunks, ev.cost.flow_steps), (4, 6, 60)
        )
