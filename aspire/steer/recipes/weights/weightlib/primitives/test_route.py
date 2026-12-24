"""CPU unit tests for route_* primitives: shapes, exact undo through apply.py, null parameter = no change."""
import sys, tempfile, torch, torch.nn as nn
sys.path.insert(0, '.')
from weightlib.primitives import route_phase_shift as ps
from recipes.weights import apply as ck


class Fake(nn.Module):
    def __init__(s):
        super().__init__()
        s.model = nn.Module(); s.model.vlm_with_expert = nn.Module(); s.model.vlm_with_expert.lm_expert = nn.Module()
        s.model.vlm_with_expert.lm_expert.layers = nn.ModuleList()
        for i in range(16):
            l = nn.Module(); l.self_attn = nn.Module()
            l.self_attn.k_proj = nn.Linear(320, 320, bias=False); l.self_attn.v_proj = nn.Linear(320, 320, bias=False)
            s.model.vlm_with_expert.lm_expert.layers.append(l)


def keys(n, seed):
    return {i: torch.randn(n, 320, generator=torch.Generator().manual_seed(seed + i)) for i in ps.LAYERS}


def test_phase_shift():
    torch.manual_seed(0); m = Fake(); P = dict(m.named_parameters())
    assert ps.align_offsets([1, 2, 3], [9, 1, 2, 8, 3]) == [1, 1, 2, 2]
    ref, prot = keys(5, 0), keys(7, 50)
    off = [0, 1, 2, -1, 3]
    p0 = ps.build(m, ref, [0] * 5, prot)
    assert all(float(v.abs().max()) == 0 for v in p0['deltas'].values()), 'null offsets must give zero delta'
    p = ps.build(m, ref, off, prot)
    for i in ps.LAYERS:
        W, D = P[ps.pname(i)].detach(), p['deltas'][ps.pname(i)]
        assert D.shape == W.shape
        assert float((D @ prot[i].T).abs().max()) < 1e-3 * float(D.abs().max() + 1), 'protected keys must be annihilated'
    # one source key: exact rotation
    one = ps.build(m, {i: ref[i][:1] for i in ps.LAYERS}, [3], None)
    for i in ps.LAYERS:
        W = P[ps.pname(i)].detach()
        want = W @ ps.rope_rotate(ref[i][:1], torch.tensor([3.]), 8)[0]
        got = (W + one['deltas'][ps.pname(i)]) @ ref[i][0]
        assert torch.allclose(got, want, atol=1e-3), float((got - want).abs().max())
    before = {k: v.detach().clone() for k, v in P.items()}
    f = tempfile.mktemp(suffix='.pt'); torch.save({'deltas': p['deltas'], 'grow': [], 'notes': p['notes']}, f)
    undo = ck.apply_module(m, f)
    assert any(not torch.equal(before[k], P[k]) for k in before)
    undo()
    assert all(torch.equal(before[k], P[k]) for k in before), 'undo must be exact'
    print('phase_shift ok')


if __name__ == '__main__':
    test_phase_shift()
    try:
        from weightlib.primitives.test_route_redirect import test_redirect; test_redirect()
    except ImportError:
        pass
