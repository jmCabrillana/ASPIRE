"""E106: where does a task live? One-demo adapters restricted to ONE expert layer (q/v rank 8), and the odd cross-attention
layers at rank 1; offline score on the other demos (lower = better; frozen and all-layer base from E102)."""
import json, sys
from pathlib import Path
sys.path.insert(0, '.')
import numpy as np
from library.tools.wspace import *
TASKS = [0, 9, 33, 47, 74, 18]
CFGS = {f'L{l}': dict(which=[l]) for l in range(16)}
CFGS['odd_r1'] = dict(which=list(range(1, 16, 2)), rank=1)
CFGS['L15_r8_800'] = dict(which=[15], steps=800)
out = Path('outputs/s6/e106.json'); res = json.loads(out.read_text()) if out.exists() else {}
e102 = json.loads(Path('outputs/s6/e102.json').read_text())
policy, lab = load()
for name, c in CFGS.items():
    c = dict(c); steps = c.pop('steps', 300)
    for t in TASKS:
        k = f'{name}:{t}'
        if k in res: continue
        e = demos('libero_90', t)
        st = fit(policy, e[:1], steps=steps, **c)
        res[k] = score(policy, lab, e[1:], st, c)
        out.write_text(json.dumps(res, indent=1))
    v = [res[f'{name}:{t}'] for t in TASKS]
    fz = np.mean([e102[str(t)]['frozen'] for t in TASKS]); b = np.mean([e102[str(t)]['demo1'] for t in TASKS])
    print(f'{name}: {np.mean(v):.3f}  (frozen {fz:.3f}, all layers {b:.3f}) gain fraction {(fz - np.mean(v)) / (fz - b):.2f}', flush=True)
