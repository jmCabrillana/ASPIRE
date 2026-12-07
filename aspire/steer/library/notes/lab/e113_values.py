"""E113 part 1: the instruction -> value association (E112, steerlib/wprog.py, key mode 'all') fitted on demo 0 of every
LIBERO-90 meta-train task: outputs/s6/e113_values.pt {task: {'k', 'u', 'kbar', 'heldout', 'frozen'}}. Dataset for the
zero-shot value predictor (part 2, e113_predict.py)."""
import json, sys, time
from pathlib import Path
sys.path[:0] = ['.', 'library']
import torch
from library.tools.wspace import *
from steerlib.wprog import Assoc, key_for, ODD
out = Path('outputs/s6/e113_values.pt'); R = torch.load(out) if out.exists() else {}
keys = torch.load('outputs/s6/e112_keys2.pt')
e102 = json.loads(Path('outputs/s6/e102.json').read_text())
policy, lab = load()
for t in [x['task'] for x in L90]:
    if t in R or t not in keys['kbar']: continue
    D = demos('libero_90', t)
    if not D: continue
    t0 = time.time()
    a = Assoc(policy, key_for(keys, keys['kbar'][t], mode='all')).fit(D[:1])
    r = a.state(); r['kbar'] = keys['kbar'][t]
    r['frozen'] = e102.get(str(t), {}).get('frozen'); r['demolora'] = e102.get(str(t), {}).get('demo1')
    if len(D) > 1:
        with a: r['heldout'] = score(policy, lab, D[1:])
    R[t] = r; torch.save(R, out)
    print(t, round(time.time() - t0), r.get('frozen'), r.get('demolora'), r.get('heldout'), flush=True)
