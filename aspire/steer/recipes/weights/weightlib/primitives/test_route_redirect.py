"""CPU tests for route_read_as and route_query_clock (shapes, null = no change, exact maps, exact undo via apply.py)."""
import sys, tempfile, torch, torch.nn as nn
sys.path.insert(0, '.')
from weightlib.primitives import route_read_as as ra, route_query_clock as qc
from weightlib.primitives.test_route import Fake, keys
from recipes.weights import apply as ck


def test_redirect():
    torch.manual_seed(0); m = Fake()
    for l in m.model.vlm_with_expert.lm_expert.layers:
        l.self_attn.q_proj = nn.Linear(720, 960, bias=False)
    P = dict(m.named_parameters())
    nid, tid = [5, 6, 7, 8], [5, 9, 9, 7, 8]
    al = ra.alignment(nid, tid)
    assert al[0] == 0 and al[2] == 3 and al[-1] == 5, al
    assert ra.changed(nid, tid) == [1], ra.changed(nid, tid)
    kN, vN, kT, vT, pk, pv = keys(5, 0), keys(5, 10), keys(6, 20), keys(6, 30), keys(7, 40), keys(7, 60)
    # null: targets equal sources -> zero delta
    p0 = ra.build(m, kN, {i: kN[i][[0, 0, 1, 2, 3, 4]] * 0 + torch.cat([kN[i][:1], kN[i]]) for i in kN}, vN,
                  {i: torch.cat([vN[i][:1], vN[i]]) for i in vN}, [1, 2, 3, 4, 5], pk, pv, which='kv')
    assert all(float(v.abs().max()) < 1e-4 for v in p0['deltas'].values()), 'null mapping must give ~zero delta'
    p = ra.build(m, kN, kT, vN, vT, al, pk, pv, only=[1])
    for i in (3, 7, 11, 15):
        for w, S, T in (('k', kN, kT), ('v', vN, vT)):
            W = P[ra.pname(i, w)].detach(); D = p['deltas'][ra.pname(i, w)]
            got = (W + D) @ S[i][1]; want = W @ T[i][al[1]]
            assert torch.allclose(got, want, atol=2e-3), float((got - want).abs().max())
            assert float((D @ (pk if w == 'k' else pv)[i].T).abs().max()) < 1e-3
    q0 = qc.build(m, 0.0)
    assert all(float(v.abs().max()) == 0 for v in q0['deltas'].values())
    q = qc.build(m, 5.0)
    before = {k: v.detach().clone() for k, v in P.items()}
    for patch in (p, q):
        f = tempfile.mktemp(suffix='.pt'); torch.save({'deltas': patch['deltas'], 'grow': [], 'notes': patch['notes']}, f)
        undo = ck.apply_module(m, f); assert any(not torch.equal(before[k], P[k]) for k in before); undo()
        assert all(torch.equal(before[k], P[k]) for k in before)
    print('read_as / query_clock ok')


if __name__ == '__main__':
    test_redirect()
