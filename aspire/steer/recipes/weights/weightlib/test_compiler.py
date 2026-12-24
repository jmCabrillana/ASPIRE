"""CPU tests for the compiler lens: spec parsing, student export exactness through library/weights/apply.py (appended units and
merged LoRA), exact detach, alias arithmetic, nats/agreement arithmetic.   python -m pytest -q weightlib/test_compiler.py"""
import sys, tempfile, os
from pathlib import Path
sys.path[:0] = [str(Path('.').resolve()), str(Path('library/weights').resolve())]
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from weightlib import compiler_core as C, compiler_closed as CC
import apply as AP

D, K = 24, 40


class MLP(nn.Module):
    def __init__(s):
        super().__init__(); s.gate_proj = nn.Linear(D, K, bias=False); s.up_proj = nn.Linear(D, K, bias=False); s.down_proj = nn.Linear(K, D, bias=False)

    def forward(s, x):
        return s.down_proj(F.silu(s.gate_proj(x)) * s.up_proj(x))


class Attn(nn.Module):
    def __init__(s):
        super().__init__(); s.q_proj = nn.Linear(D, D, bias=False); s.v_proj = nn.Linear(D, 8, bias=False)


class Layer(nn.Module):
    def __init__(s):
        super().__init__(); s.mlp = MLP(); s.self_attn = Attn()

    def forward(s, x):
        return x + s.mlp(x) + s.self_attn.q_proj(x) + s.self_attn.v_proj(x).repeat(1, 3)


class Fake(nn.Module):
    def __init__(s):
        super().__init__()
        s.model = nn.Module(); s.model.vlm_with_expert = nn.Module(); s.model.vlm_with_expert.lm_expert = nn.Module()
        s.model.vlm_with_expert.lm_expert.layers = nn.ModuleList([Layer() for _ in range(3)])

    def forward(s, x):
        for l in s.model.vlm_with_expert.lm_expert.layers:
            x = l(x)
        return x


def _save(p):
    f = tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name; torch.save(p, f); return f


def test_parse(tmp_path=None):
    d = tempfile.mkdtemp()
    for i in range(3):
        open(os.path.join(d, f"episode_{i}.npz"), "w").close()
    spec = f'''program demo   # comment
bank S files={d}/episode_{{0-1}}.npz role=target teacher=edit
bank O files={d}/episode_2.npz role=protect teacher=frozen instr="put the bowl on the plate"
closed alias("plate", "stove")
closed edit("ckpt/x.pt")
student u = units(layers=(4, 5), k=32, lr=1e-3)
student l = lora(where="expert", rank=4)
distil steps=500 lr=2e-4
check agree(S) >= 0.8
check nats(O) <= 2.5
'''
    P = C.parse(spec)
    assert P.name == "demo" and len(P.banks["S"].files) == 2 and P.banks["O"].instr == "put the bowl on the plate"
    assert P.closed == [("alias", ("plate", "stove")), ("edit", ("ckpt/x.pt",))]
    assert P.students["u"] == ("units", (), {"layers": (4, 5), "k": 32, "lr": 1e-3})
    assert P.distil["steps"] == 500 and P.checks == [("agree", "S", ">=", 0.8), ("nats", "O", "<=", 2.5)]


def _perturb(st):
    with torch.no_grad():
        for p in st.parameters():
            p.add_(torch.randn_like(p) * 0.3)


def test_units_export_exact_and_detach():
    torch.manual_seed(0); m = Fake(); x = torch.randn(5, D); y0 = m(x).clone()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    st = C.UnitsStudent(m, layers=(0, 2), k=6)
    assert torch.allclose(m(x), y0)                                         # D = 0 at init: identity change
    _perturb(st); y1 = m(x).clone(); assert (y1 - y0).abs().max() > 1e-3
    assert st.dof() == 2 * 6 * 3 * D
    patch = st.patch(); st.detach(); assert torch.allclose(m(x), y0)
    undo = AP.apply_module(m, _save(patch)); y2 = m(x).clone(); undo()
    assert torch.allclose(y1, y2, atol=1e-5)
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items()) and torch.allclose(m(x), y0)
    assert CC.count(patch) == {"changed": 0, "added": 2 * 6 * 3 * D, "total": 2 * 6 * 3 * D}


def test_lora_export_exact():
    torch.manual_seed(1); m = Fake(); x = torch.randn(5, D); y0 = m(x).clone()
    st = C.LoraStudent(m, where="expert", rank=2, layers=[1])
    assert torch.allclose(m(x), y0)
    _perturb(st); y1 = m(x).clone(); patch = st.patch(); st.detach(); assert torch.allclose(m(x), y0)
    assert set(patch["deltas"]) == {"model.vlm_with_expert.lm_expert.layers.1.self_attn.q_proj.weight",
                                    "model.vlm_with_expert.lm_expert.layers.1.self_attn.v_proj.weight"}
    undo = AP.apply_module(m, _save(patch)); y2 = m(x).clone(); undo()
    assert torch.allclose(y1, y2, atol=1e-5) and torch.allclose(m(x), y0)


def test_alias_rows():
    class Tok:
        def __call__(s, t, add_special_tokens=False):
            return {"input_ids": {" plate": [3], " stove": [5], " left plate": [7, 3]}[t]}
    emb = torch.randn(10, 4)
    p = CC.alias("plate", "stove", emb=emb, tok=Tok()); dl = p["deltas"][CC.EMB]
    assert torch.allclose(emb[3] + dl[3], emb[5]) and dl[[0, 1, 2, 4, 5, 6, 7, 8, 9]].abs().max() == 0
    try:
        CC.alias("left plate", "stove", emb=emb, tok=Tok()); assert False
    except ValueError:
        pass


def test_nats_agreement():
    rng = np.random.default_rng(0); a = rng.normal(size=(6, 50, 7)); var = np.full(6, 0.5)
    assert C.kl_nats(a, a, var) == 0
    b = a.copy(); b[:, :10, 0] += 1.0                                       # 10 entries shifted by 1: 10 / (2*.5) = 10 nats
    assert abs(C.kl_nats(a, b, var) - 10) < 1e-9
    b2 = a.copy(); b2[:, 10:, :] += 5                                       # beyond the executed prefix: invisible
    assert C.kl_nats(a, b2, var) == 0
    assert C.agreement(a, a, b) == 1.0 and C.agreement(b, a, b) == 0.0
    s = rng.normal(size=(4, 6, 50, 7)); v = C.sampling_var(s); assert v.shape == (6,) and (v > 0).all()
