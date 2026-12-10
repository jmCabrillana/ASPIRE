"""Summarise episode traces: per episode success, lever-on t, final eef, min z after lever on, gripper state, logged goal."""
import json, sys, glob
import numpy as np
for f in sorted(glob.glob(sys.argv[1] + '/episode_*.json'), key=lambda s: int(s.split('_')[-1][:-5])):
    d = json.load(open(f)); tr = d['trace']; st = tr['steps']; log = tr.get('log', [])
    on = next((e['t'] for e in log if e['key'] in ('lever_on', 'reanchor_on')), None)
    pl = next((e['value']['delta_cm'] for e in log if e['key'] == 'place'), None)
    E = np.array([s['eef'] for s in st]); T = np.array([s['t'] for s in st]); G = np.array([s['gripper'] for s in st])
    after = T >= (on or 10**9)
    print(Path := f.split('/')[-1], 'succ', d['success'], 'on', on, 'delta', pl, 'final', E[-1].round(3).tolist(),
          'minz_after_on', E[after, 2].min().round(3) if after.any() else None, 'grip_end', round(float(G[-1]), 4),
          'rel', next((e['t'] for e in log if e['key'] in ('release', 'release_lever')), None))
