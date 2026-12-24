"""CPU tests for repair_stack: null, exact composition, undo through apply.py, random_like norms."""
import sys, tempfile, torch, torch.nn as nn
sys.path.insert(0, '.')
from weightlib.primitives.repair_stack import stack, scaled, random_like
from recipes.weights import apply as ck


class MLP(nn.Module):
    def __init__(s):
        super().__init__(); s.gate_proj = nn.Linear(4, 3, bias=False); s.up_proj = nn.Linear(4, 3, bias=False); s.down_proj = nn.Linear(3, 4, bias=False)
    def forward(s, x): return s.down_proj(nn.functional.silu(s.gate_proj(x)) * s.up_proj(x))


class Pol(nn.Module):
    def __init__(s):
        super().__init__(); s.mlp = MLP(); s.q = nn.Linear(4, 4, bias=False)
    def forward(s, x): return s.mlp(s.q(x))


def unit(seed):
    g = torch.Generator().manual_seed(seed)
    return dict(mlp="mlp", gate=torch.randn(2, 4, generator=g), up=torch.randn(2, 4, generator=g), down=torch.randn(4, 2, generator=g))


def main():
    torch.manual_seed(0); m = Pol(); x = torch.randn(5, 4); y0 = m(x).detach()
    a = {"deltas": {"q.weight": torch.randn(4, 4) * .1}, "grow": [unit(1)], "notes": "a"}
    b = {"deltas": {"q.weight": torch.randn(4, 4) * .1}, "grow": [unit(2)], "notes": "b"}
    assert stack([]) == {"deltas": {}, "grow": [], "notes": ""}
    s = stack([a, b]); assert torch.allclose(s["deltas"]["q.weight"], a["deltas"]["q.weight"] + b["deltas"]["q.weight"]); assert len(s["grow"]) == 2
    with tempfile.TemporaryDirectory() as d:
        torch.save(s, f"{d}/s.pt"); undo = ck.apply_module(m, f"{d}/s.pt"); y1 = m(x).detach(); undo()
        assert torch.equal(m(x).detach(), y0), "undo not exact"; assert (y1 - y0).abs().max() > 1e-4
        z = scaled(s, 0.0); torch.save(z, f"{d}/z.pt"); undo = ck.apply_module(m, f"{d}/z.pt"); assert torch.allclose(m(x).detach(), y0, atol=1e-6); undo()
    r = random_like(s); assert abs(float(r["deltas"]["q.weight"].norm() - s["deltas"]["q.weight"].norm())) < 1e-4
    assert abs(float(r["grow"][0]["down"].norm() - s["grow"][0]["down"].norm())) < 1e-4
    print("repair_stack tests pass")


if __name__ == "__main__":
    main()
