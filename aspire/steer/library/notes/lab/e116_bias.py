"""E116: IS A ONE-DEMO TASK A BIAS? One additive vector on the expert residual (720 numbers, no key, fires for every instruction)
fitted to demo 0, at expert layer L (single) or at 3 layers; offline error on held-out demos 1-2 vs frozen / demolora /
association (E113). Args: tasks."""
import json, sys
from pathlib import Path
sys.path[:0] = ['.', 'library']
import torch
from library.tools.wspace import *
from steerlib.wprog import Vec
TASKS = [int(x) for x in sys.argv[1].split(',')]
R = torch.load('outputs/s6/e113_values.pt')
out = Path('outputs/s6/e116.json'); res = json.loads(out.read_text()) if out.exists() else {}
policy, lab = load()
for t in TASKS:
    if str(t) in res: continue
    D = demos('libero_90', t)
    r = {'frozen': R[t]['frozen'], 'demolora': R[t]['demolora'], 'assoc': R[t].get('heldout')}
    for name, Ls in (('v7', [7]), ('v11', [11]), ('v15', [15]), ('v3_7_11', [3, 7, 11])):
        v = Vec(policy, Ls).fit(D[:1])
        with v: r[name] = score(policy, lab, D[1:])
        r[name + '_norm'] = [float(v.v[L].norm()) for L in Ls]
    res[str(t)] = r; out.write_text(json.dumps(res, indent=1))
    print(t, r, flush=True)
