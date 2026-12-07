"""E105: one-demo compile recipes, offline (fit on demo 0, score on the task's other demos). Tasks: validation scenes."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, '.')
import numpy as np, torch
from library.tools.wspace import *
TASKS = [6, 9, 10, 33, 34, 56, 59, 76, 0, 18, 27, 47]
CFGS = {
 'mt200x4': dict(f='mt', steps=200, accum=4),
 'odd_xattn': dict(f='base', which=list(range(1, 16, 2))),
 'even_self': dict(f='base', which=list(range(0, 16, 2))),
 'v_only': dict(f='base', targets=('v_proj',)),
 'r2': dict(f='base', rank=2),
 'steps100': dict(f='base', steps=100),
 'steps800': dict(f='base', steps=800),
}
out = Path('outputs/s6/e105.json'); res = json.loads(out.read_text()) if out.exists() else {}
e102 = json.loads(Path('outputs/s6/e102.json').read_text())
policy, lab = load()
for name, c in CFGS.items():
    c = dict(c); f = c.pop('f'); steps = c.pop('steps', 300); accum = c.pop('accum', 4)
    for t in TASKS:
        k = f'{name}:{t}'
        if k in res: continue
        e = demos('libero_90', t)
        st = fit_mt(policy, e[:1], steps=steps, accum=accum, **c) if f == 'mt' else fit(policy, e[:1], steps=steps, **c)
        res[k] = score(policy, lab, e[1:], st, c)
        print(k, round(res[k], 3), 'base', round(e102[str(t)]['demo1'], 3), 'frozen', round(e102[str(t)]['frozen'], 3), flush=True)
        out.write_text(json.dumps(res, indent=1))
for name in CFGS:
    v = [res[f'{name}:{t}'] for t in TASKS if f'{name}:{t}' in res]
    print(name, np.mean(v).round(3), 'base', np.mean([e102[str(t)]['demo1'] for t in TASKS]).round(3))
