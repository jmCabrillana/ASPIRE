"""E102: one-demo LoRA (baseline recipe) for every libero_90 meta-train task; offline score on the other demos of the task.
Saves states to library/adapters/s6_task/l90_<t>_d0.pt and results to outputs/s6/e102.json."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, '.')
import torch
from library.tools.wspace import *
out = Path('outputs/s6'); out.mkdir(parents=True, exist_ok=True)
res = json.loads((out / 'e102.json').read_text()) if (out / 'e102.json').exists() else {}
policy, lab = load()
for t in L90:
    k = str(t['task'])
    if k in res: continue
    e = demos('libero_90', t['task'])
    if len(e) < 2: res[k] = {'n_demos': len(e)}; continue
    t0 = time.time()
    st = fit(policy, e[:1])
    torch.save(st, f"library/adapters/s6_task/l90_{k}_d0.pt")
    res[k] = {'n_demos': len(e), 'frozen': score(policy, lab, e[1:]), 'demo1': score(policy, lab, e[1:], st),
              'train': score(policy, lab, e[:1], st), 's': time.time() - t0}
    print(k, res[k], flush=True)
    (out / 'e102.json').write_text(json.dumps(res, indent=1))
