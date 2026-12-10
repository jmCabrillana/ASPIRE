"""E125b = E125 + SPECIFICITY: detector negatives also include trained-suite frames (old tasks, not the 4 --damage tasks), and
the writes are fitted with a PROTECT loss (flow loss towards the frozen chunk on the demo frames under the 4 most similar other
instructions and on old-task frames). Args as E125 + lam.
E125 (target 3): DEDICATED TASK PATH offline. Bank of negatives = demo 0 of every libero_90 meta-train task (3 frames each);
for each target task: closed-form gates at expert L3/L7/L11 (detector of the instruction in its scene, hard negatives = the demo's
frames under the 12 bank instructions sharing most words), k=4 (u, w) pairs per layer fitted on demo 0 through the gates.
Report: offline error on held-out demos 1-2 (frozen / demolora / assoc from E113, task path), gate values on own held-out demos,
on the two most similar scene-mates (their own instruction) and on trained-suite frames, and the scene-mates' error change (leak).
Args: tasks. Out: outputs/s7/e125.json"""
import json, sys
from pathlib import Path
sys.path[:0] = ['.', 'library']
import numpy as np
import torch
from library.tools.wspace import load, demos, score, demo_files
from steer.lab import Lab
from steerlib.taskpath import TaskPath, build_bank, words

TASKS = [int(x) for x in sys.argv[1].split(',')]
Ls = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [3, 7, 11]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 4
TAG = sys.argv[4] if len(sys.argv) > 4 else 'prot'
LAM = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
policy, lab = load()
split = json.load(open('outputs/meta/split.json'))
mt = [t for t in split['meta_train'] if t['suite'] == 'libero_90']
info = {t['task']: t for t in mt}
bank_f = Path(f'library/edits/s7/taskpath_bank_L{"_".join(map(str, Ls))}.pt')
bank_f.parent.mkdir(parents=True, exist_ok=True)
if bank_f.exists():
    bank = torch.load(bank_f)
else:
    items = []
    for t in mt:
        f = demo_files('libero_90', t['task'])
        if f:
            items.append((Lab.load(f[0]), t['instruction']))
    bank = build_bank(policy, lab, items, Ls)
    torch.save(bank, bank_f)
    print('bank', len(items), 'tasks', flush=True)
OLD = [f'outputs/programs/none/libero_spatial__{k}/episode_0.npz' for k in range(1, 10)] + \
      [f'outputs/programs/none/libero_goal__{k}/episode_0.npz' for k in (1, 4, 6, 8, 9)]
old_eps = [Lab.load(f) for f in OLD]
old_f = Path(f'library/edits/s7/taskpath_oldbank_L{"_".join(map(str, Ls))}.pt')
if old_f.exists():
    oldb = torch.load(old_f)
else:
    oldb = build_bank(policy, lab, [(e, e.instruction) for e in old_eps], Ls); torch.save(oldb, old_f)
bank = {'X': {L: torch.cat([bank['X'][L], oldb['X'][L]]) for L in Ls}, 'instr': bank['instr'] + oldb['instr']}
R6 = torch.load('outputs/s6/e113_values.pt')
out = Path(f'outputs/s7/e125_{TAG}.json'); res = json.loads(out.read_text()) if out.exists() else {}
spatial = [Lab.load(f'outputs/programs/none/libero_spatial__{k}/episode_0.npz') for k in (0, 4, 8)]
for t in TASKS:
    if str(t) in res:
        continue
    D = demos('libero_90', t)
    instr = info[t]['instruction']
    mates = sorted([m for m in mt if m['scene'] == info[t]['scene'] and m['task'] != t],
                   key=lambda m: -len(words(m['instruction']) & words(instr)) / len(words(m['instruction']) | words(instr)))[:2]
    tp = TaskPath(policy, Ls, k=K).detect(lab, D[:1], instr, bank, log=lambda s: print(t, s, flush=True))
    pairs = [(D[0].obs(i), h) for i in range(0, len(D[0]), 2) for h in tp.hard[:4]] + \
            [(e.obs(min(int(fr * len(e)), len(e) - 1)), e.instruction) for e in old_eps for fr in (0.1, 0.5, 0.8)]
    tp.fit(D[:1], protect=tp.protect_examples(lab, pairs), lam=LAM)
    r = {'frozen': R6[t]['frozen'], 'demolora': R6[t]['demolora'], 'assoc': R6[t].get('heldout'), 'size': tp.n_params()}
    with tp:
        r['taskpath'] = score(policy, lab, D[1:])
    r['gate_own_heldout'] = [tp.gate_values(lab, ep.obs(i), instr) for ep in D[1:] for i in (0, len(ep) // 2)]
    r['mates'] = {}
    for m in mates:
        Dm = demos('libero_90', m['task'])
        if not Dm:
            continue
        g = [tp.gate_values(lab, Dm[0].obs(i), m['instruction']) for i in (0, len(Dm[0]) // 2)]
        f0 = score(policy, lab, Dm[:2])
        with tp:
            f1 = score(policy, lab, Dm[:2])
        r['mates'][m['task']] = dict(instr=m['instruction'], gate=g, frozen=f0, with_path=f1)
    r['gate_spatial'] = [tp.gate_values(lab, ep.obs(i), ep.instruction) for ep in spatial for i in (0, len(ep) // 2)]
    res[str(t)] = r; out.write_text(json.dumps(res, indent=1))
    print(t, {k: r[k] for k in ('frozen', 'demolora', 'assoc', 'taskpath')}, 'mates',
          {k: (round(v['frozen'], 3), round(v['with_path'], 3), np.round(np.mean([list(x.values()) for x in v['gate']]), 2)) for k, v in r['mates'].items()},
          'gate own', np.round(np.mean([list(x.values()) for x in r['gate_own_heldout']], 0), 2),
          'gate spatial max', np.round(np.max([list(x.values()) for x in r['gate_spatial']]), 3), flush=True)
