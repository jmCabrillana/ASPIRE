"""E118 (session 7, target 1): data for compiling the session-4 internal controller (dest_swap_kb) into weights.
For every chunk of saved episodes (dest_swap_kb swap runs + frozen runs on trained/swap layouts), capture the input of the expert
MLPs (post-norm residual, i.e. what a new neuron's gate/up rows would read) at layers LS, mean over action tokens, last flow step
and mean over flow steps; per-token for L0 at the last step. Labels: the teacher's tracker delta (recomputed offline from the
first frame, as dest_swap_kb does), the teacher's lever command at the chunk (from its log), hold flags, eef, gripper.
Out: outputs/s7/e118.pt"""
import json, sys, glob
from pathlib import Path
sys.path[:0] = ['.', 'library']
import numpy as np
import torch
from library.tools.wspace import load
from steer.hooks import layers
from steerlib import scene

LS = [0, 1, 2, 4, 8]
LIB = Path('library')
policy, lab = load()
vla = policy.policy
EXP = layers(policy, 'expert')

SRC = []
for k in (0, 2, 4, 5, 7, 9):
    SRC += [('kb', 'libero_spatial_swap', k, f) for f in sorted(glob.glob(f'outputs/programs/dest_swap_kb/libero_spatial_swap__{k}/episode_*.npz'))]
for k in range(10):
    SRC += [('none', 'libero_spatial', k, f) for f in sorted(glob.glob(f'outputs/programs/none/libero_spatial__{k}/episode_*.npz'))]
    SRC += [('none', 'libero_spatial_swap', k, f) for f in sorted(glob.glob(f'outputs/programs/none/libero_spatial_swap__{k}/episode_*.npz'))]
print(len(SRC), 'episodes', flush=True)

buf = {}
def mk(L):
    def pre(m, inp):
        buf.setdefault(L, []).append(inp[0].detach()[0].float())     # (50, 720) per flow step
    return pre

hs = [EXP[L].mlp.register_forward_pre_hook(mk(L)) for L in LS]
rows = []
X = {L: {'last': [], 'mean': []} for L in LS}
TOK0 = []
for ei, (kind, suite, task, f) in enumerate(SRC):
    ep = lab.load(f)
    js = json.loads(Path(f.replace('.npz', '.json')).read_text())
    log = js['trace'].get('log', []) if isinstance(js.get('trace'), dict) else []
    r = np.load(LIB / 'references' / f'libero_spatial__{task}.npz')
    ref_img, place = r['image'], r['place']
    F_ref = scene.patch_features(vla, ref_img); F_live = scene.patch_features(vla, ep.data['agentview_image'][0])
    u = scene.project(place)[0] if np.ndim(scene.project(place)) > 1 else scene.project(place)
    m = scene.region(F_ref, u, tau=0.3, radius=4)
    duv, s, s0 = scene.track(F_ref, m, F_live)
    delta = (scene.backproject(u + duv, place[2]) - scene.backproject(u, place[2]))[:2]
    on_t = next((e['t'] for e in log if e['key'] == 'lever_on'), None)
    rel_t = next((e['t'] for e in log if e['key'] == 'release'), None)
    fbs = [(e['t'], np.array(e['value']['cmd_cm']) / 100) for e in log if e['key'] == 'fb']
    for i in range(len(ep)):
        t = int(ep.data['t'][i])
        buf.clear()
        lab.chunk(ep.obs(i), ep.instruction)
        for L in LS:
            a = torch.stack(buf[L])                                   # (steps, 50, 720)
            X[L]['last'].append(a[-1].mean(0).cpu()); X[L]['mean'].append(a.mean((0, 1)).cpu())
        TOK0.append(torch.stack(buf[0])[-1].half().cpu())
        on = on_t is not None and t >= on_t and (rel_t is None or t < rel_t)
        cmd = delta.copy()
        for tf, c in fbs:
            if tf <= t:
                cmd = c
        rows.append(dict(kind=kind, suite=suite, task=task, ep=ei, file=f, t=t, success=ep.success,
                         eef=ep.data['robot0_eef_pos'][i].tolist(), grip=ep.data['robot0_gripper_qpos'][i].tolist(),
                         delta=delta.tolist(), track_score=float(s), place=place.tolist(), lever_on=bool(on),
                         cmd=(cmd if on else np.zeros(2)).tolist()))
    if ei % 10 == 0:
        print(ei, f, len(rows), np.round(delta * 100, 1), flush=True)
for h in hs:
    h.remove()
Path('outputs/s7').mkdir(parents=True, exist_ok=True)
torch.save({'rows': rows, 'X': {L: {k: torch.stack(v) for k, v in d.items()} for L, d in X.items()},
            'tok0': torch.stack(TOK0)}, 'outputs/s7/e118.pt')
print('done', len(rows))
