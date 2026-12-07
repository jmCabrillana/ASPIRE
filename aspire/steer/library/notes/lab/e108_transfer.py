"""E108: what does task A's one-demo adapter do on task B of the same scene? And does it read the instruction?
(a) transfer matrix within scenes: err(adapter_A, demos of B, instruction B) - err(frozen, same); diagonal on A's demos 1-2.
(b) instruction swap: adapter_A on A's demos 1-2 with instruction B: error w.r.t. A's actions (if the adapter is keyed on the
    scene it still produces A's actions; if on the instruction, the error rises toward frozen)."""
import json, sys, collections
from pathlib import Path
sys.path.insert(0, '.')
import numpy as np, torch
from library.tools.wspace import *
out = Path('outputs/s6/e108.json'); res = json.loads(out.read_text()) if out.exists() else {'T': {}, 'swap': {}, 'frozen': {}}
policy, lab = load()
by = collections.defaultdict(list)
for t in L90:
    if Path(f'library/adapters/s6_task/l90_{t["task"]}_d0.pt').exists():
        by[t['scene']].append(t['task'])
def relabel(eps, instr):
    import copy
    o = [copy.copy(e) for e in eps]
    for e in o: e.instruction = instr
    return o
for scene, ts in by.items():
    if len(ts) < 2: continue
    D = {t: demos('libero_90', t) for t in ts}
    for b in ts:
        if str(b) not in res['frozen']:
            res['frozen'][str(b)] = score(policy, lab, D[b])
    for a in ts:
        st = torch.load(f'library/adapters/s6_task/l90_{a}_d0.pt')
        for b in ts:
            k = f'{a}>{b}'
            if k in res['T']: continue
            res['T'][k] = score(policy, lab, D[b] if a != b else D[a][1:], st)
        for b in ts[:3]:
            if b == a: continue
            k = f'{a}|{b}'
            if k not in res['swap']:
                res['swap'][k] = score(policy, lab, relabel(D[a][1:], INSTR[b]), st)
        out.write_text(json.dumps(res, indent=1))
    print(scene, 'done', flush=True)
