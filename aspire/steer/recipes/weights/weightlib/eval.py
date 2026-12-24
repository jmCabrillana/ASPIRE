"""Matched offline scoring. Only the model loader needs the simulator imports."""

from dataclasses import dataclass
from contextlib import nullcontext
import numpy as np
import torch
from library.steerlib import knobs

FEATURES = tuple(knobs.E42)
SCALE = np.array([0.03, 0.03, 0.03, 0.3, 0.3, 0.3, 0.5, 0.05], np.float32)


def features(a):
    """E42, (...,50,7) -> (...,8). Preserve torch autograd and NumPy type."""
    x = torch.as_tensor(a)
    if x.shape[-2:] != (50, 7):
        raise ValueError(x.shape)
    f = knobs._torch_feats(x.reshape(-1, 50, 7), "e42").reshape(*x.shape[:-2], 8)
    return f if torch.is_tensor(a) else f.numpy()


def extras(a):
    a = np.asarray(a)
    g = a[..., 6]

    def first(mask):
        return np.where(mask.any(-1), mask.argmax(-1), 50)

    return dict(
        d10=a[..., :10, :3].clip(-1, 1).sum(-2) * knobs.STEP,
        close=first(g > 0),
        release=first(g < 0),
    )


@dataclass
class Passes:
    chunks: int = 0
    batches: int = 0
    flow_steps: int = 0
    reverse_batches: int = 0
    reverse_chunks: int = 0


def load_core():
    from recipes.weights.core import Core

    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 9_600_000_000 / torch.cuda.get_device_properties(0).total_memory)
    )
    c = Core()
    c.pol.config.n_action_steps = 10
    assert c.m.config.num_steps == 10 and c.m.config.chunk_size == 50
    return c


class Evaluator:
    def __init__(self, core=None, seed=0, bs=8):
        self.core = core if core is not None else load_core()
        self.seed, self.bs, self.cost = seed, bs, Passes()

    def run(self, items, *, grad=False, bs=None):
        bs = self.bs if bs is None else bs
        if not items or bs < 1:
            raise ValueError("empty batch or invalid batch size")
        a = self.core.run(items, seed=self.seed, bs=bs, grad=grad)
        self.cost.chunks += len(items)
        self.cost.batches += (len(items) + bs - 1) // bs
        self.cost.flow_steps += len(items) * self.core.m.config.num_steps
        return a

    def reverse(self, n):
        self.cost.reverse_batches += 1
        self.cost.reverse_chunks += n

    def paired(self, items, patch=None, other=None):
        """Return matched actions, feature differences and first-ten diagnostics."""
        from .kernel import applied

        other = items if other is None else other
        if len(items) != len(other):
            raise ValueError("unmatched observations")
        a = self.run(items)
        with applied(self.core.pol, patch) if patch is not None else nullcontext():
            b = self.run(other)
        return dict(
            base=a,
            changed=b,
            delta=features(b) - features(a),
            before=extras(a),
            after=extras(b),
        )
