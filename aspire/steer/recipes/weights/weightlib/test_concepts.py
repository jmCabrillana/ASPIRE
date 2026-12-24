"""CPU tests for weightlib/concepts_core.py (pure parts of concept_write): run  python weightlib/test_concepts.py"""
import sys
sys.path.insert(0, '.')
import numpy as np, torch
from weightlib import concepts_core as cc


def test_memit_exact_and_protect():
    torch.manual_seed(0)
    d_in, d_out, n = 40, 12, 5
    W = torch.randn(d_out, d_in)
    K = torch.randn(n, d_in)
    R = torch.randn(n, d_out)
    # generic statistics concentrated on a subspace orthogonal-ish to K
    G = torch.randn(200, d_in)
    C0 = G.T @ G / 200
    dW = cc.memit(W, K, R, C0, prot=1e-6)
    assert dW.shape == W.shape
    assert torch.allclose(K @ dW.T, R, atol=1e-3), 'near-exact fit at prot -> 0'
    dW1 = cc.memit(W, K, R, C0, prot=10.0)
    # stronger protection: smaller effect on generic inputs and smaller norm
    assert float((G @ dW1.T).norm()) < float((G @ dW.T).norm())
    assert float(dW1.norm()) < float(dW.norm())
    assert torch.equal(cc.memit(W, K, torch.zeros_like(R), C0), torch.zeros_like(W)), 'null target -> null edit'
    assert torch.allclose(cc.memit(W, K, R, C0, alpha=2.0), 2 * cc.memit(W, K, R, C0), atol=1e-5)


def test_emb_rows():
    E = torch.arange(30.).reshape(10, 3)
    D = cc.emb_rows(E, [2, 5, 5, 7], [4, 6, 1, 7])
    assert torch.equal((E + D)[2], E[4]) and torch.equal((E + D)[5], E[6]), 'first mapping of a repeated id wins'
    assert torch.equal(D[7], torch.zeros(3)), 'identical id is not changed'
    assert int((D.abs().sum(1) > 0).sum()) == 2


def test_random_like():
    d = torch.randn(7, 9)
    r = cc.random_like(d, 3)
    assert abs(float(r.norm()) - float(d.norm())) < 1e-4 and not torch.allclose(r, d)
    assert torch.equal(cc.random_like(torch.zeros(3, 3), 1), torch.zeros(3, 3))
    assert torch.equal(cc.random_like(d, 3), r), 'seeded'


def test_align_span_and_span_of():
    assert cc.align_span(1, 3) == [2] and cc.align_span(2, 2) == [0, 1] and cc.align_span(3, 2) == [0, 0, 1] or cc.align_span(3, 2) == [0, 1, 1]
    assert cc.align_span(2, 4) == [0, 3]
    assert cc.span_of([1, 2, 9, 9, 3, 4], [1, 2, 7, 3, 4]) == (2, 4)
    assert cc.span_of([5, 1, 2], [6, 1, 2]) == (0, 1)


def test_scores():
    fA = np.zeros((4, 8)); fB = np.ones((4, 8))
    s = cc.write_scores(fA, fB, fB)
    assert abs(s['rec'] - 1) < 1e-9 and abs(s['e42'] - 1) < 1e-9
    s = cc.write_scores(fA, fB, fA)
    assert abs(s['rec']) < 1e-9 and abs(s['e42']) < 1e-9 and abs(s['gap'] - 1) < 1e-9
    s = cc.write_scores(fA, fB, 0.5 * fB)
    assert abs(s['rec'] - .5) < 1e-9 and abs(s['e42'] - .75) < 1e-9
    assert cc.drift(fA, fA) == 0


def test_apply_patch_undo():
    m = torch.nn.Linear(4, 3, bias=False)
    w0 = m.weight.detach().clone()
    undo = cc.apply_patch(m, {'deltas': {'weight': torch.ones(3, 4)}})
    assert torch.allclose(m.weight, w0 + 1)
    undo()
    assert torch.equal(m.weight, w0)


def test_randomize_rows():
    from weightlib import concepts_atlas as ca
    D = torch.zeros(50, 6); D[3] = torch.arange(6.); D[9] = 1.
    R = ca.randomize({'deltas': {'e': D}}, seed=1)['deltas']['e']
    nz = (R.norm(dim=1) > 0).nonzero().flatten().tolist()
    assert nz == [3, 9], 'random control touches only the edited rows'
    assert torch.allclose(R.norm(dim=1)[[3, 9]], D.norm(dim=1)[[3, 9]], atol=1e-5)
    W = torch.randn(5, 4)
    Rw = ca.randomize({'deltas': {'w': W}}, seed=2)['deltas']['w']
    assert abs(float(Rw.norm()) - float(W.norm())) < 1e-4 and (Rw != 0).all()


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
