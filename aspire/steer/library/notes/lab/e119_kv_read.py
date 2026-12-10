"""E119: can a programmed expert cross-attention head READ THE PLATE POSITION? The odd expert layers apply their own k_proj/v_proj
to the VLM's post-RoPE keys and values of the prefix. Capture these inputs (expert L1, L3) on the agentview tokens of saved frames
and test: (a) plate-token detection from keys (logistic, CV by layout), (b) token grid position from values (ridge, CV by episode).
Plate pixel = reference place point + the layout's median tracked delta (E118 rows), projected into the raw image.
Out: outputs/s7/e119.pt"""
import sys
from pathlib import Path
sys.path[:0] = ['.', 'library']
import numpy as np
import torch
from library.tools.wspace import load
from steer.hooks import layers
from steerlib import scene

LS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 3, 5]
OUT = sys.argv[2] if len(sys.argv) > 2 else 'outputs/s7/e119.pt'
policy, lab = load()
EXP = layers(policy, 'expert')
D = torch.load('outputs/s7/e118.pt')
R = D['rows']
lay = np.array([(r['suite'][-4:] == 'swap') * 100 + r['task'] for r in R])
delta = np.array([r['delta'] for r in R])
med = {l: np.median(delta[lay == l], 0) for l in set(lay)}

buf = {}
def mk(L, name):
    def pre(m, inp):
        if (L, name) not in buf:
            buf[(L, name)] = inp[0].detach()[0].float().cpu()     # (177, 320) prefix keys / values (first call = step 1)
    return pre
hs = []
for L in LS:
    hs.append(EXP[L].self_attn.k_proj.register_forward_pre_hook(mk(L, 'k')))
    hs.append(EXP[L].self_attn.v_proj.register_forward_pre_hook(mk(L, 'v')))

K = {L: [] for L in LS}; V = {L: [] for L in LS}; meta = []
seen = {}
for i, r in enumerate(R):
    n = seen.get(r['ep'], 0)
    if n >= 3:                                   # first 3 chunks of each episode (arm far from the plate)
        continue
    seen[r['ep']] = n + 1
    ep = lab.load(r['file'])
    k = int(np.searchsorted(ep.data['t'], r['t']))
    buf.clear()
    lab.chunk(ep.obs(k), ep.instruction)
    for L in LS:
        K[L].append(buf[(L, 'k')][:64]); V[L].append(buf[(L, 'v')][:64])
    l = (r['suite'][-4:] == 'swap') * 100 + r['task']
    p = np.array(r['place']); p[:2] += med[l]
    uv = np.asarray(scene.project(p)).reshape(-1)[:2]
    meta.append(dict(ep=r['ep'], lay=int(l), uv=uv.tolist(), t=r['t']))
for h in hs:
    h.remove()
torch.save({'K': {L: torch.stack(v) for L, v in K.items()}, 'V': {L: torch.stack(v) for L, v in V.items()}, 'meta': meta},
           OUT)
print('saved', len(meta))
