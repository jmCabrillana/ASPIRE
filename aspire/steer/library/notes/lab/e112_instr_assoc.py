"""E112: INSTRUCTION -> BEHAVIOUR ASSOCIATIONS WRITTEN AS RANK-ONE EDITS (weight programming, ROME-style).

In the expert's cross-attention layers (odd L) v_proj maps the VLM's cached prefix VALUES (64+64 image tokens, 48 language tokens,
1 state token; 320-d) into what the action tokens read. A rank-one edit dW = u k*^T writes value u on every prefix token in
proportion to k*^T x. Key k* = C^-1 kbar / (kbar^T C^-1 kbar), kbar = mean language-token value of the task's instruction, C = second
moment of ALL prefix tokens of many tasks (images and other instructions) -> the edit fires on this instruction's words and ~not on
images or other instructions. Value u (320 numbers per layer) is fitted to ONE demo (flow loss, gradient on u only).

(a) DISSECTION: where do the v8 / demolora adapters write in these layers? relative change |dW x| / |W x| per prefix segment.
(b) ASSOCIATION: offline error on the task's held-out demos 1-2; specificity = change of error on scene-mate tasks (own instruction).
Args: tasks (comma list), layers (comma list of odd layers or 'odd'), steps, lr."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, '.')
import numpy as np, torch
from library.tools.wspace import *
from steer.hooks import layers
from steer import lora

TASKS = [int(x) for x in sys.argv[1].split(',')]
LAY = list(range(1, 16, 2)) if sys.argv[2] == 'odd' else [int(x) for x in sys.argv[2].split(',')]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 200
LR = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-2
out = Path('outputs/s6/e112.json'); res = json.loads(out.read_text()) if out.exists() else {}
policy, lab = load()
E = layers(policy, 'expert')
dev = next(policy.policy.parameters()).device


def lang_mask(obs, instr):
    b = policy.pre(dict(policy.batch(obs, instr)))
    return b['observation.language.attention_mask'][0].bool().cpu()


@torch.no_grad()
def capture(obs, instr, Ls):
    got, hs = {}, []
    for L in Ls:
        hs.append(E[L].self_attn.v_proj.register_forward_pre_hook(lambda m, i, L=L: got.__setitem__(L, i[0][0].float().cpu())))
    try:
        lab.chunk(obs, instr)
    finally:
        for h in hs: h.remove()
    return got


# ---- key statistics over many tasks (2 observations per task)
stats = Path('outputs/s6/e112_keys2.pt')
if stats.exists():
    K = torch.load(stats)
else:
    S = {L: torch.zeros(320, 320) for L in LAY_ALL} if (LAY_ALL := list(range(1, 16, 2))) else None
    n, kbar, ltok = 0, {}, {}
    for t in L90:
        eps = demos('libero_90', t['task'], [0])
        if not eps: continue
        ep = eps[0]
        for i in (0, len(ep) // 2):
            g = capture(ep.obs(i), ep.instruction, LAY_ALL); m = lang_mask(ep.obs(i), ep.instruction)
            for L in LAY_ALL:
                x = g[L]; S[L] += x.T @ x;
            n += x.shape[0]
            kb = {L: g[L][128:176][m].mean(0) for L in LAY_ALL}
            ltok.setdefault(t['task'], {L: g[L][128:176][m] for L in LAY_ALL})
            prev = kbar.get(t['task'])
            kbar[t['task']] = kb if prev is None else {L: (prev[L] + kb[L]) / 2 for L in LAY_ALL}
    K = {'C': {L: S[L] / n for L in LAY_ALL}, 'kbar': kbar, 'ltok': ltok}
    torch.save(K, stats)
    print('keys built', n, flush=True)


import os
KEYMODE = os.environ.get('KEYMODE', 'all')     # all: C over every prefix token | lang: C over OTHER instructions' words


def lang_cov(t, L):
    X = torch.stack([K['kbar'][b][L] for b in K['kbar'] if b != t])        # one mean per other instruction
    T = torch.cat([K['ltok'][b][L] for b in K['ltok'] if b != t]) if 'ltok' in K else X
    return T.T @ T / len(T)


def key(t, L, ridge=0.05):
    C = K['C'][L] if KEYMODE == 'all' else lang_cov(t, L) + (0.1 * K['C'][L] if KEYMODE == 'mix' else 0)
    C = C + ridge * C.diag().mean() * torch.eye(320)
    kb = K['kbar'][t][L]; ks = torch.linalg.solve(C, kb)
    return ks / (ks @ kb)


# ---- (a) dissection of trained adapters
def dissect(st_path, t):
    st = torch.load(st_path)
    ep = demos('libero_90', t, [0])[0]; o = ep.obs(len(ep) // 2)
    base = capture(o, ep.instruction, LAY)
    with attached(policy, {'rank': 8, 'targets': ['q_proj', 'v_proj'], 'where': 'expert'}, st):
        got = {}
        hs = [E[L].self_attn.v_proj.register_forward_hook(lambda m, i, o_, L=L: got.__setitem__(L, (i[0][0].float().cpu(), o_[0].float().cpu()))) for L in LAY]
        with torch.no_grad(): lab.chunk(o, ep.instruction)
        for h in hs: h.remove()
    m = lang_mask(o, ep.instruction); r = {}
    for L in LAY:
        x, y = got[L]; y0 = x.to(dev).to(E[L].self_attn.v_proj.weight.dtype) @ E[L].self_attn.v_proj.weight.T
        y0 = y0.float().cpu(); d = (y - y0).norm(dim=-1) / y0.norm(dim=-1).clamp_min(1e-6)
        r[L] = {'img': float(d[:64].mean()), 'img2': float(d[64:128].mean()), 'lang': float(d[128:176][m].mean()),
                'state': float(d[176]), 'lang_vs_pad': float(d[128:176][~m].mean()) if (~m).any() else None}
    return r


# ---- (b) association: dW = u k*^T at layers LAY, u fitted on demo 0
class Assoc:
    def __init__(self, t, Ls):
        self.k = {L: key(t, L).to(dev) for L in Ls}
        self.u = {L: torch.zeros(320, device=dev, requires_grad=True) for L in Ls}
        self.hs = []

    def on(self):
        for L in self.k:
            def h(m, i, o, L=L):
                a = (i[0].float() @ self.k[L]).unsqueeze(-1) * self.u[L]
                return o + a.to(o.dtype)
            self.hs.append(E[L].self_attn.v_proj.register_forward_hook(h))

    def off(self):
        for h in self.hs: h.remove()
        self.hs = []

    def fit(self, eps, steps, lr, accum=4, seed=0):
        data = list(lora.examples(policy, eps)); vla = policy.policy
        for p in vla.parameters(): p.requires_grad_(False)
        opt = torch.optim.Adam(list(self.u.values()), lr=lr); g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed); vla.train(); self.on()
        try:
            for s in range(steps):
                for i in torch.randint(len(data), (accum,), generator=g).tolist():
                    loss, _ = vla.forward(policy.pre(dict(data[i]))); (loss / accum).backward()
                opt.step(); opt.zero_grad()
        finally:
            vla.eval(); self.off()


def score_with(assoc, eps):
    assoc.on()
    try:
        return score(policy, lab, eps)
    finally:
        assoc.off()


e102 = json.loads(Path('outputs/s6/e102.json').read_text())
for t in TASKS:
    tag = f'{t}|{",".join(map(str, LAY))}|{STEPS}|{LR}' + ('' if KEYMODE == 'all' else '|' + KEYMODE)
    if tag in res: continue
    r = {}
    for name, p in () if KEYMODE != 'all' else (('v8', f'outputs/adapt/s6_v8/libero_90__{t}/a0.pt'), ('demolora', f'library/adapters/s6_task/l90_{t}_d0.pt')):
        if Path(p).exists():
            r['dissect_' + name] = dissect(p, t)
    D = demos('libero_90', t)
    t0 = time.time(); A = Assoc(t, LAY); A.fit(D[:1], STEPS, LR); r['fit_s'] = time.time() - t0
    r['u_norm'] = {L: float(A.u[L].norm()) for L in LAY}
    r['frozen'] = e102.get(str(t), {}).get('frozen'); r['demolora'] = e102.get(str(t), {}).get('demo1')
    r['assoc_heldout'] = score_with(A, D[1:]); r['assoc_train'] = score_with(A, D[:1])
    mates = [x['task'] for x in L90 if x['scene'] == SCENE[t] and x['task'] != t][:3]
    r['spec'] = {}
    for b in mates:
        Db = demos('libero_90', b, [1, 2])
        if Db: r['spec'][b] = {'frozen': score(policy, lab, Db), 'assoc': score_with(A, Db)}
    torch.save({'k': {L: v.cpu() for L, v in A.k.items()}, 'u': {L: v.detach().cpu() for L, v in A.u.items()}, 'task': t},
               f'outputs/s6/e112_assoc_{t}_{"-".join(map(str, LAY))}{"" if KEYMODE == "all" else "_" + KEYMODE}.pt')
    res[tag] = r; out.write_text(json.dumps(res, indent=1))
    print(t, {k: v for k, v in r.items() if not k.startswith('dissect')}, flush=True)
