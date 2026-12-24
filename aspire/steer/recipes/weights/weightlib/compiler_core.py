"""compiler lens · core: spec language, students (distillation sites), offline measurement, pass log.

SPEC (one statement per line, '#' comments; values are Python literals, globs allowed in files):
  program NAME
  bank NAME files=GLOB[,GLOB] role=target|protect|check teacher=frozen|edit|instr:"..." [instr="..."] [success=1] [every=1] [upto=0]
        role target : distillation teacher = the CLOSED-FORM-EDITED model (rollouts of it, or relabelled plans)
        role protect: distillation teacher = the FROZEN model on that input (protected behaviour)
        role check  : measured only (never trained on); teacher says which plan is "right" on it
        instr       : the instruction the STUDENT sees (default: the one saved in the episode)
  closed STATEMENT(args)                # pass 1, weightlib/compiler_closed: edit("path") | alias("A","B") | ...
  student NAME = lora(where="expert", rank=4, targets="q_proj,v_proj", layers=None) | units(layers=(4,), k=32)
  distil steps=2000 lr=1e-4 targets="rollout"|"relabel" balance=1
  check agree(BANK) >= 0.8              # offline acceptance (all must pass)
  check nats(BANK) <= 2.0

PASS LOG (one JSON line per pass in lens_compiler/out/<program>.passes.jsonl): pass name, component label
(closed-form / hand-designed / distilled), weights changed (nonzero delta entries) and added (appended units), trainable degrees of
freedom, per bank: nats vs frozen, nats vs teacher, agreement, and whether each check passed.

NATS. For one frame, the policy's plan is treated as an isotropic Gaussian centred at the first `H` (=10, the executed prefix)
tokens of the denoised chunk (dims x, y, z, grip), with sigma^2 = the frozen policy's own across-noise-seed variance on that frame
(4 seeds). nats(a, b) = ||mu_a - mu_b||^2 / (2 sigma^2) = KL between the two Gaussians; reported as the mean over the bank.
AGREEMENT on a bank = fraction of frames whose candidate plan is closer to the bank's teacher plan than to the alternative
(target banks: alternative = frozen; protect/check banks with teacher=frozen: alternative = the closed-form edit).
"""
from __future__ import annotations
import ast, glob, json, math, re
from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIMS = [0, 1, 2, 6]
H = 10


# ------------------------------------------------------------------ spec
@dataclass
class Bank:
    name: str
    files: list
    role: str
    teacher: str = "frozen"
    instr: str | None = None
    success: int = 1
    every: int = 1
    upto: int = 0          # >0: only chunk indices < upto (e.g. the reach phase)
    label: str = ""        # rollout (executed actions) | relabel (teacher's plan on the frame); default: distil targets=


@dataclass
class Program:
    name: str = "unnamed"
    banks: dict = field(default_factory=dict)
    closed: list = field(default_factory=list)
    students: dict = field(default_factory=dict)
    distil: dict = field(default_factory=lambda: {"steps": 2000, "lr": 1e-4, "targets": "rollout", "balance": 1})
    checks: list = field(default_factory=list)


def _kv(text):
    """k=v pairs with python-literal values (strings may be bare if no spaces)."""
    out = {}
    for m in re.finditer(r'(\w+)=("(?:[^"\\]|\\.)*"|\'[^\']*\'|\([^)]*\)|\[[^\]]*\]|\S+)', text):
        k, v = m.group(1), m.group(2)
        try:
            out[k] = ast.literal_eval(v)
        except Exception:
            out[k] = v
    return out


def _call(text):
    """'name(a, b, k=v)' -> (name, args tuple, kwargs dict)."""
    node = ast.parse(text.strip(), mode="eval").body
    assert isinstance(node, ast.Call), text
    return node.func.id, tuple(ast.literal_eval(a) for a in node.args), {k.arg: ast.literal_eval(k.value) for k in node.keywords}


def expand(files):
    out = []
    for g in files.split(","):
        m = re.search(r"\{(\d+)-(\d+)\}", g)
        gs = [g[:m.start()] + str(i) + g[m.end():] for i in range(int(m.group(1)), int(m.group(2)) + 1)] if m else [g]
        for x in gs:
            out += sorted(glob.glob(x))
    return out


def parse(text) -> Program:
    P = Program()
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        kw, _, rest = line.partition(" ")
        if kw == "program":
            P.name = rest.strip()
        elif kw == "bank":
            name, _, rest2 = rest.strip().partition(" ")
            d = _kv(rest2)
            P.banks[name] = Bank(name=name, files=expand(d.pop("files")), **d)
        elif kw == "closed":
            n, a, k = _call(rest)
            P.closed.append((n, a))
        elif kw == "student":
            name, _, call = rest.partition("=")
            P.students[name.strip()] = _call(call)
        elif kw == "distil":
            P.distil.update(_kv(rest))
        elif kw == "check":
            m = re.match(r"(\w+)\((\w+)\)\s*(>=|<=)\s*([-\d.eE]+)", rest.strip())
            assert m, rest
            P.checks.append((m.group(1), m.group(2), m.group(3), float(m.group(4))))
        else:
            raise ValueError(f"unknown statement {kw!r}")
    return P


def check_ok(kind, op, thr, row):
    v = row[{"agree": "agree", "nats": "nats_frozen", "nats_teacher": "nats_teacher"}[kind]]
    return bool(v >= thr if op == ">=" else v <= thr), v


# ------------------------------------------------------------------ students (trainable sites)
class UnitsMLP(nn.Module):
    """SwiGLU MLP + k appended trainable units: y = mlp(x) + D (silu(G x) * (U x)). Exported as an apply.py 'grow' entry, which
    concatenates the units to gate/up/down and is EXACTLY the same function."""

    def __init__(self, mlp, k, init=1.0, seed=0):
        super().__init__()
        self.mlp = mlp
        d = mlp.gate_proj.in_features
        g = torch.Generator().manual_seed(seed)
        dev = mlp.gate_proj.weight.device
        self.G = nn.Parameter((torch.randn(k, d, generator=g) * init / math.sqrt(d)).to(dev))
        self.U = nn.Parameter((torch.randn(k, d, generator=g) * init / math.sqrt(d)).to(dev))
        self.D = nn.Parameter(torch.zeros(d, k, device=dev))

    def forward(self, x):
        xf = x.float()
        return self.mlp(x) + ((F.silu(xf @ self.G.T) * (xf @ self.U.T)) @ self.D.T).to(x.dtype)


class Student:
    kind = "?"

    def parameters(self):
        raise NotImplementedError

    def dof(self):
        return sum(p.numel() for p in self.parameters())

    def detach(self):
        raise NotImplementedError

    def patch(self):
        raise NotImplementedError


class UnitsStudent(Student):
    kind = "units"

    def __init__(self, vla, layers=(4,), k=32, where="expert", init=1.0, seed=0):
        self.vla = vla
        root = vla.model.vlm_with_expert
        self.layers_mod = root.lm_expert.layers if where == "expert" else root.get_vlm_model().text_model.layers
        self.prefix = ("model.vlm_with_expert.lm_expert.layers" if where == "expert"
                       else "model.vlm_with_expert.vlm.model.text_model.layers")
        self.slots = []
        for i in layers:
            layer = self.layers_mod[i]
            w = UnitsMLP(layer.mlp, k, init, seed + i)
            layer.mlp = w
            self.slots.append((i, w))

    def parameters(self):
        for _, w in self.slots:
            yield from (w.G, w.U, w.D)

    def detach(self):
        for i, w in self.slots:
            self.layers_mod[i].mlp = w.mlp
        self.slots = []

    def patch(self):
        return {"deltas": {}, "grow": [{"mlp": f"{self.prefix}.{i}.mlp", "gate": w.G.detach().cpu().float(),
                                        "up": w.U.detach().cpu().float(), "down": w.D.detach().cpu().float()}
                                       for i, w in self.slots], "notes": f"distilled units {[i for i, _ in self.slots]}"}


class LoraStudent(Student):
    kind = "lora"

    def __init__(self, vla, where="expert", rank=4, targets="q_proj,v_proj", layers=None, alpha=None):
        from steer import lora
        self.vla, self.lora = vla, lora
        names = {id(m): n for n, m in vla.named_modules()}
        self.ads = []
        alpha = alpha if alpha is not None else float(rank)          # alpha/r = 1, as X1's I (rank 16, alpha 16)
        for w in where.split(","):
            if w == "vision":
                ad = _vision_attach(vla, targets.split(","), rank, alpha)
            else:
                ad = lora.attach(_P(vla), targets=tuple(targets.split(",")), where=w, rank=rank, alpha=alpha, which=layers)
            self.ads.append(ad)
        self.names = [(names[id(m.base)], m) for ad in self.ads for _, _, m in ad.slots]

    def parameters(self):
        for ad in self.ads:
            yield from ad.parameters()

    def detach(self):
        for ad in self.ads:
            self.lora.detach(_P(self.vla), ad)
        self.ads = []

    def patch(self):
        return {"deltas": {f"{n}.weight": (m.scale * m.B.detach().float() @ m.A.detach().float()).cpu() for n, m in self.names},
                "grow": [], "notes": "distilled LoRA merged"}


class _P:                       # steer.lora / hooks expect an object with .policy
    def __init__(self, vla):
        self.policy = vla


def _vision_attach(vla, targets, rank, alpha):
    from steer import lora
    vm = vla.model.vlm_with_expert.get_vlm_model().vision_model
    ad = lora.Adapter()
    for layer in vm.encoder.layers:
        for parent in (layer.self_attn, layer.mlp):
            for nm in targets:
                lin = getattr(parent, nm, None)
                if isinstance(lin, nn.Linear):
                    w = lora.LoRALinear(lin, rank, alpha)
                    setattr(parent, nm, w)
                    ad.slots.append((parent, nm, w))
    return ad


def make_student(vla, call):
    name, args, kw = call
    if name == "units":
        return UnitsStudent(vla, *args, **kw)
    if name == "lora":
        return LoraStudent(vla, *args, **kw)
    raise ValueError(name)


# ------------------------------------------------------------------ data
def frames(bank: Bank, load):
    """[(obs, instruction_student, executed_chunk)] from the bank's episodes. load = steer.lab.Lab.load."""
    out = []
    for f in bank.files:
        e = load(f)
        if bank.success and not e.success:
            continue
        for i in range(0, min(len(e), bank.upto) if bank.upto else len(e), bank.every):
            a = e.actions(i, 50)
            if len(a) == 0:
                continue
            out.append((e.obs(i), bank.instr or e.instruction, np.asarray(a, np.float32)))
    return out


def kl_nats(a, b, var):
    """a, b: (N, 50, 7) plans; var: (N,) frozen sampling variance. Mean over frames of ||a-b||^2 / (2 var) on the executed prefix."""
    d = (a[:, :H][:, :, DIMS] - b[:, :H][:, :, DIMS]) ** 2
    return float(np.mean(d.reshape(len(d), -1).sum(1) / (2 * var)))


def agreement(c, t, alt):
    dt = ((c[:, :H][:, :, DIMS] - t[:, :H][:, :, DIMS]) ** 2).reshape(len(c), -1).sum(1)
    da = ((c[:, :H][:, :, DIMS] - alt[:, :H][:, :, DIMS]) ** 2).reshape(len(c), -1).sum(1)
    return float(np.mean(dt < da))


def sampling_var(plans_by_seed):
    """plans_by_seed: (S, N, 50, 7) -> (N,) mean per-entry variance over seeds on the executed prefix (floored)."""
    x = plans_by_seed[:, :, :H][..., DIMS]
    return np.maximum(x.var(0).reshape(x.shape[1], -1).mean(1), 1e-5)


def bank_row(name, role, cand, frozen, teacher, alt, var):
    return {"bank": name, "role": role, "n": int(len(cand)), "nats_frozen": kl_nats(cand, frozen, var),
            "nats_teacher": kl_nats(cand, teacher, var), "agree": agreement(cand, teacher, alt)}
