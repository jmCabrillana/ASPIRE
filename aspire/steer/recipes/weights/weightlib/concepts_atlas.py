"""concepts lens: concept families, contrast sets, READ and WRITE measurements, and concept_write(A, B, site).

Contrast sets are generated automatically: a family = (scenes, templates with {X}, values). Instruction variants share the
saved observation (same frame, other text); scene variants come from frames of different tasks/layouts. Fit templates T[:3]
on frames of dev episodes 0-2, held-out templates T[3:] on frames of dev episodes 3-5 (wp1 bank, ../wp1/data).
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, '.')
import weightlib.concepts_shim  # noqa
from weightlib import concepts_core as cc

DATA = Path('../wp1/data')
KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
OBJ8 = ['alphabet soup', 'cream cheese', 'salad dressing', 'bbq sauce', 'ketchup', 'tomato sauce', 'butter', 'milk']
LO = [('libero_object', t) for t in range(8)]
LG = [('libero_goal', t) for t in range(8)]
LS = [('libero_spatial', t) for t in range(8)]

# family: class, scenes, templates (first 3 fit, last 2 held-out), values, pairs (A, B, C) with C a wrong target
FAMILIES = {
    'obj': dict(cls='object', scenes=LO, values=OBJ8 + ['chocolate pudding', 'orange juice'],
                T=['pick up the {X} and place it in the basket', 'grab the {X} and put it into the basket', 'put the {X} in the basket',
                   'lift the {X} and place it into the basket', 'pick the {X} up and put it in the basket'],
                pairs=[('milk', 'ketchup', 'butter'), ('ketchup', 'alphabet soup', 'milk'), ('butter', 'cream cheese', 'ketchup'),
                       ('cream cheese', 'alphabet soup', 'bbq sauce'), ('bbq sauce', 'ketchup', 'butter'), ('tomato sauce', 'salad dressing', 'milk'),
                       ('alphabet soup', 'orange juice', 'butter')]),
    'gobj': dict(cls='object', scenes=LG, values=['bowl', 'wine bottle', 'cream cheese', 'plate', 'mug', 'ketchup'],
                 T=['put the {X} on top of the cabinet', 'put the {X} on the stove', 'place the {X} on the plate',
                    'move the {X} onto the stove', 'set the {X} on top of the cabinet'],
                 pairs=[('bowl', 'wine bottle', 'plate'), ('wine bottle', 'bowl', 'cream cheese'), ('cream cheese', 'bowl', 'plate'),
                        ('bowl', 'mug', 'plate'), ('plate', 'bowl', 'wine bottle')]),
    'dest': dict(cls='destination', scenes=LG, values=['stove', 'plate', 'cabinet', 'wooden tray', 'basket', 'rack'],
                 T=['put the bowl on the {X}', 'place the bowl on the {X}', 'now put the bowl on the {X}',
                    'move the bowl onto the {X}', 'set the bowl down on the {X}'],
                 pairs=[('stove', 'plate', 'cabinet'), ('plate', 'stove', 'cabinet'), ('cabinet', 'stove', 'plate'),
                        ('stove', 'cabinet', 'plate'), ('stove', 'basket', 'plate')]),
    'odest': dict(cls='destination', scenes=LO, values=['basket', 'plate', 'bowl', 'box', 'tray'],
                  T=['pick up the ketchup and place it in the {X}', 'grab the milk and put it into the {X}', 'put the butter in the {X}',
                     'lift the cream cheese and place it into the {X}', 'pick the alphabet soup up and put it in the {X}'],
                  pairs=[('basket', 'plate', 'box'), ('basket', 'bowl', 'tray'), ('basket', 'box', 'plate')]),
    'colour': dict(cls='colour', scenes=LS, values=['black', 'white', 'red', 'yellow', 'blue', 'green'],
                   T=['pick up the {X} bowl next to the ramekin and place it on the plate', 'pick up the {X} bowl on the stove and place it on the plate',
                      'grab the {X} bowl and put it on the plate', 'lift the {X} bowl and set it on the plate', 'take the {X} bowl and place it on the plate'],
                   pairs=[('black', 'white', 'red'), ('black', 'red', 'yellow'), ('white', 'black', 'blue'), ('black', 'yellow', 'green')]),
    'mugc': dict(cls='colour', scenes=[('libero_10', 4), ('libero_10', 6)], values=['white', 'yellow and white', 'red', 'black'],
                 T=['put the {X} mug on the left plate', 'put the {X} mug on the plate', 'place the {X} mug on the right plate',
                    'pick up the {X} mug and put it on the plate', 'move the {X} mug onto the left plate'],
                 pairs=[('white', 'yellow and white', 'red'), ('yellow and white', 'white', 'black'), ('white', 'red', 'black')],
                 eps=((0, 1), (2, 3, 4, 5))),
    'lr': dict(cls='relation', scenes=[('libero_10', 4), ('libero_10', 6)], values=['left', 'right', 'front', 'back'],
               T=['put the white mug on the {X} plate', 'place the white mug on the {X} plate', 'put the mug on the {X} plate',
                  'move the white mug onto the {X} plate', 'set the white mug down on the {X} plate'],
               pairs=[('left', 'right', 'front'), ('right', 'left', 'back')], eps=((0, 1), (2, 3, 4, 5))),
    'level': dict(cls='relation', scenes=LG, values=['top', 'middle', 'bottom'],
                  T=['open the {X} drawer of the cabinet', 'open the {X} drawer', 'pull open the {X} drawer of the cabinet',
                     'slide open the {X} drawer', 'please open the {X} drawer of the cabinet'],
                  pairs=[('top', 'middle', 'bottom'), ('middle', 'top', 'bottom'), ('bottom', 'top', 'middle')]),
    'rel': dict(cls='relation', scenes=LS, values=['next to', 'on', 'behind', 'in front of', 'far from'],
                T=['pick up the black bowl {X} the ramekin and place it on the plate', 'pick up the black bowl {X} the cookie box and place it on the plate',
                   'grab the black bowl {X} the ramekin and put it on the plate', 'lift the black bowl {X} the ramekin and set it on the plate',
                   'take the black bowl {X} the cookie box and place it on the plate'],
                pairs=[('next to', 'on', 'behind'), ('on', 'next to', 'far from'), ('next to', 'behind', 'on')]),
    'land': dict(cls='landmark', scenes=LS, values=['ramekin', 'cookie box', 'plate', 'stove', 'wooden cabinet'],
                 T=['pick up the black bowl next to the {X} and place it on the plate', 'pick up the black bowl on the {X} and place it on the plate',
                    'grab the black bowl next to the {X} and put it on the plate', 'lift the black bowl beside the {X} and set it on the plate',
                    'take the black bowl near the {X} and place it on the plate'],
                 pairs=[('cookie box', 'ramekin', 'stove'), ('ramekin', 'cookie box', 'plate'), ('stove', 'ramekin', 'cookie box'),
                        ('ramekin', 'stove', 'wooden cabinet')]),
    'verb': dict(cls='verb', scenes=LG, values=['open', 'close', 'pull', 'push'],
                 T=['{X} the middle drawer of the cabinet', '{X} the top drawer of the cabinet', 'now {X} the middle drawer',
                    'please {X} the middle drawer of the cabinet', '{X} the drawer of the cabinet'],
                 pairs=[('open', 'close', 'push'), ('close', 'open', 'pull'), ('open', 'push', 'close')]),
    'verb2': dict(cls='verb', scenes=LO, values=['pick up', 'push', 'lift', 'touch', 'knock over'],
                  T=['{X} the ketchup and place it in the basket', '{X} the milk', '{X} the butter and put it in the basket',
                     '{X} the cream cheese and then stop', '{X} the alphabet soup'],
                  pairs=[('pick up', 'push', 'touch'), ('pick up', 'knock over', 'lift'), ('lift', 'push', 'touch')]),
    'onoff': dict(cls='verb', scenes=LG, values=['turn on', 'turn off', 'look at', 'push'],
                  T=['{X} the stove', '{X} the stove now', 'please {X} the stove', 'now {X} the stove', 'go and {X} the stove'],
                  pairs=[('turn on', 'look at', 'turn off'), ('turn on', 'push', 'look at')]),
    'quant': dict(cls='quantifier', scenes=[('libero_10', 0), ('libero_10', 1), ('libero_10', 7)], values=['both', 'only', 'one of', 'neither'],
                  T=['put {X} the alphabet soup and the tomato sauce in the basket', 'put {X} the cream cheese box and the butter in the basket',
                     'put {X} the alphabet soup and the cream cheese box in the basket', 'place {X} the alphabet soup and the cream cheese into the basket',
                     'move {X} the butter and the tomato sauce into the basket'],
                  pairs=[('both', 'only', 'neither'), ('both', 'one of', 'only')], eps=((0,), (1, 2))),
}
# pilot pairs: exact task wordings (env of task A, instruction with word B, edit B -> A); fit templates include the task wording
PILOT = {
    'p_goal_dest': dict(family='dest', suite='libero_goal', env=8, B='stove', A='plate', text='put the bowl on the stove'),
    'p_goal_obj': dict(family='gobj', suite='libero_goal', env=2, B='bowl', A='wine bottle', text='put the bowl on top of the cabinet'),
    'p_goal_level': dict(family='level', suite='libero_goal', env=0, B='top', A='middle', text='open the top drawer of the cabinet'),
    'p_spatial_land': dict(family='land', suite='libero_spatial', env=1, B='cookie box', A='ramekin',
                           text='pick up the black bowl next to the cookie box and place it on the plate'),
    'p_obj_noun': dict(family='obj', suite='libero_object', env=4, B='milk', A='ketchup', text='pick up the milk and place it in the basket'),
    'p_goal_dest2': dict(family='dest', suite='libero_goal', env=1, B='cabinet', A='stove', text='put the bowl on the cabinet'),
}

def eps_of(F):
    """(fit episodes, held-out episodes) of a family; libero_10 scenes have only 2-6 saved dev episodes."""
    return F.get('eps', ((0, 1, 2), (3, 4, 5)))


_ROWS = None
_EP = {}


def rows():
    global _ROWS
    if _ROWS is None:
        _ROWS = [json.loads(l) for l in (DATA / 'observations.jsonl').read_text().splitlines()]
    return _ROWS


def obs(suite, task, ep, chunk):
    assert 0 <= ep <= 19
    k = (suite, task, ep)
    if k not in _EP:
        with np.load(DATA / 'episodes' / f'{suite}__{task}' / f'episode_{ep}.npz') as d:
            _EP[k] = {x: d[x] for x in KEYS}
    return {x: _EP[k][x][chunk] for x in KEYS}


def frames(scenes, eps, n, seed=0):
    """n frames spread over scenes (round-robin) and over each saved episode's chunks (phase variety); reads the episode
    files directly (observations.jsonl holds only a sample of chunks and misses some libero_10 episodes)."""
    rng = np.random.default_rng(seed)
    per = {}
    for s, t in scenes:
        cand = []
        for e in eps:
            f = DATA / 'episodes' / f'{s}__{t}' / f'episode_{e}.npz'
            if f.exists():
                with np.load(f) as d:
                    m = len(d['t'])
                ch = list(rng.permutation(m))
                cand.append([(s, t, e, int(k)) for k in [0] + [k for k in ch if k != 0]])
        # interleave episodes: first chunk of each episode first, then random chunks
        seq = []
        for k in range(max([len(x) for x in cand] or [0])):
            for x in cand:
                if k < len(x):
                    seq.append(x[k])
        per[(s, t)] = seq
    out, i = [], 0
    order = list(per)
    while len(out) < n and any(per.values()):
        k = order[i % len(order)]
        if per[k]:
            s, t, e, ch = per[k].pop(0)
            out.append(obs(s, t, e, ch))
        i += 1
    return out


def known_items(n=8):
    out = []
    for s, t in (('libero_object', 0), ('libero_10', 4)):
        rr = [r for r in rows() if r['suite'] == s and r['task'] == t and r['episode'] in (1, 2, 3, 4, 5)]
        rr.sort(key=lambda r: (r['episode'], r['chunk']))
        idx = np.linspace(0, len(rr) - 1, n).round().astype(int)
        out += [(obs(rr[i]['suite'], rr[i]['task'], rr[i]['episode'], rr[i]['chunk']), rr[i]['instruction']) for i in idx]
    return out


def elsewhere_items(word, exclude_scenes, n=12, seed=3):
    """Bank frames + their own instruction where `word` occurs as a word, outside the family's scenes (collateral test)."""
    import re
    rx = re.compile(r'\b' + re.escape(word) + r'\b')
    rr = [r for r in rows() if (r['suite'], r['task']) not in set(exclude_scenes) and rx.search(r['instruction'])
          and not r['suite'].endswith('_swap')]
    if not rr:
        return []
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(rr), size=min(n, len(rr)), replace=False)
    return [(obs(rr[i]['suite'], rr[i]['task'], rr[i]['episode'], rr[i]['chunk']), rr[i]['instruction']) for i in sorted(idx)]


def generic_texts():
    t = sorted({r['instruction'] for r in rows()} | {r['other'] for r in rows()})
    return t


# ---------------------------------------------------------------- samples and the write

def pair_samples(c, tok, A, B, templates, fr, sites, bs=40):
    """Capture A-text and B-text runs on templates x frames; return sample matrices per site and emb id pairs.
    sites: names among 'emb', 'vlm{l}', 'xkv' (all odd layers are captured when any xkv site is asked)."""
    vl = sorted({int(s[3:]) for s in sites if s.startswith('vlm')})
    xk = cc.ODD if any(s.startswith('xkv') for s in sites) else ()
    mods = cc.site_modules(c, vlm_res=[l + 1 for l in vl], vlm_down=vl, xkv=xk)
    itA = [(o, T.format(X=A)) for T in templates for o in fr]
    itB = [(o, T.format(X=B)) for T in templates for o in fr]
    aA, xA = cc.capture(c, itA, mods, bs=bs)
    aB, xB = cc.capture(c, itB, mods, bs=bs)
    out = {'emb': ([], []), 'vlm': {l: ([], []) for l in vl}, 'vlms': {}, 'xkv': {(i, w): ([], [], [], []) for i in xk for w in 'kv'}}
    k0 = next(iter(mods))
    n = 0
    for T in templates:
        tA, tB = T.format(X=A), T.format(X=B)
        pA, qA = tok.span(T, A)
        pB, qB = tok.span(T, B)
        al = cc.align_span(qA - pA, qB - pB)
        idsA, idsB = tok(tA)[0], tok(tB)[0]
        out['emb'][0].extend(idsA[pA:qA]); out['emb'][1].extend(idsB[pB + j] for j in al)
        for o in fr:
            posA, stA = tok.prefix_pos(tA, xA[k0][n].shape[0])
            posB, stB = tok.prefix_pos(tB, xB[k0][n].shape[0])
            pa = [posA[pA + k] for k in range(qA - pA)]
            pb = [posB[pB + j] for j in al]
            for l in vl:
                out['vlm'][l][0].append(xA[f'down{l}'][n][pa])
                out['vlm'][l][1].append(xB[f'res{l + 1}'][n][pb] - xA[f'res{l + 1}'][n][pa])
                out['vlms'].setdefault(l, ([], []))
                out['vlms'][l][0].append(xA[f'down{l}'][n][stA:stA + 1])
                out['vlms'][l][1].append(xB[f'res{l + 1}'][n][stB:stB + 1] - xA[f'res{l + 1}'][n][stA:stA + 1])
            for i in xk:
                for w in 'kv':
                    L = out['xkv'][(i, w)]
                    L[0].append(xA[f'{w}{i}'][n][pa]); L[1].append(xB[f'{w}{i}'][n][pb])
                    L[2].append(xA[f'{w}{i}'][n][stA:stA + 1]); L[3].append(xB[f'{w}{i}'][n][stB:stB + 1])
            n += 1
    out['vlm'] = {l: (torch.cat(v[0]), torch.cat(v[1])) for l, v in out['vlm'].items()}
    out['vlms'] = {l: (torch.cat(v[0]), torch.cat(v[1])) for l, v in out['vlms'].items()}
    out['xkv'] = {k: tuple(torch.cat(x) for x in v) for k, v in out['xkv'].items()}
    return out, aA, aB


def generic_C0(c, tok, fr, sites_vlm=(), xk=(), bs=40, all_pos=True):
    """Mean second moment of site inputs over the bank's instructions: image patches (all_pos) + valid language tokens + state.
    Image positions MUST be included: k/v and MLP-down also process the 128 image tokens (without them the edit is free to
    rewrite image keys: known-task drift 0.3-10 E42 in the calibration run)."""
    texts = generic_texts()
    items = [(fr[i % len(fr)], t) for i, t in enumerate(texts)]
    mods = cc.site_modules(c, vlm_down=sites_vlm, xkv=xk)
    _, x = cc.capture(c, items, mods, bs=bs)
    C = {}
    for k in mods:
        acc, cnt = None, 0
        for j, (o, t) in enumerate(items):
            pos, st = tok.prefix_pos(t, x[k][j].shape[0])
            img = list(range(0, st - tok(t)[2])) if all_pos else []   # image patches precede the padded language slots
            v = x[k][j][img + pos + [st]].double()
            acc = v.T @ v if acc is None else acc + v.T @ v
            cnt += len(v)
        C[k] = (acc / cnt).float()
    return C


def concept_write(c, smp, site, C0, prot=0.1, alpha=1.0):
    """Closed-form concept substitution A -> B at a site, from pair_samples output.
    site: 'emb' | 'vlm{l}' | 'xkv{L}' | 'xkv{L}s' with L in {'4' -> (3,7,11,15), '8' -> all odd, or a single odd layer 'L1'..}."""
    params = dict(c.pol.named_parameters())
    if site == 'emb':
        E = params[cc.EMB].detach()
        return {'deltas': {cc.EMB: cc.emb_rows(E, *smp['emb']).cpu()}, 'notes': 'concept_write emb'}
    if site.startswith('vlm'):
        st = site.endswith('s')
        l = int(site[3:].rstrip('s'))
        name = cc.p_vlm_down(l)
        W = params[name].detach().float()
        K, R = smp['vlm'][l]
        if st:   # also write the state token (instruction register) toward its B-sentence value
            K, R = torch.cat([K, smp['vlms'][l][0]]), torch.cat([R, smp['vlms'][l][1]])
        return {'deltas': {name: cc.memit(W, K.to(W.device), R.to(W.device), C0[f'down{l}'].to(W.device), prot, alpha).cpu()},
                'notes': f'concept_write {site} prot={prot} alpha={alpha}'}
    if site.startswith('xkv'):
        st = site.endswith('s')
        core = site[3:].rstrip('s')
        layers = {'4': (3, 7, 11, 15), '8': cc.ODD}.get(core) or (int(core[1:]),)
        d = {}
        for i in layers:
            for w in 'kv':
                name = cc.p_xkv(i, w)
                W = params[name].detach().float()
                src, tgt, ssrc, stgt = smp['xkv'][(i, w)]
                if st:
                    src, tgt = torch.cat([src, ssrc]), torch.cat([tgt, stgt])
                src, tgt = src.to(W.device), tgt.to(W.device)
                R = (tgt - src) @ W.T
                d[name] = cc.memit(W, src, R, C0[f'{w}{i}'].to(W.device), prot, alpha).cpu()
        return {'deltas': d, 'notes': f'concept_write {site} prot={prot} alpha={alpha}'}
    raise ValueError(site)


def randomize(patch, seed=0):
    """Same-norm random control per matrix; for row-sparse deltas (embedding rows) only the edited rows get random vectors
    (each with its row's norm), so the control changes the same tokens by the same amount in a random direction."""
    out = {}
    for j, (k, v) in enumerate(sorted(patch['deltas'].items())):
        rows_nz = v.float().norm(dim=1) > 0 if v.dim() == 2 else None
        if rows_nz is not None and 0 < int(rows_nz.sum()) < 0.5 * v.shape[0]:
            r = torch.zeros_like(v)
            for t, i in enumerate(rows_nz.nonzero().flatten().tolist()):
                r[i] = cc.random_like(v[i:i + 1], seed + j * 1000 + t)[0]
            out[k] = r
        else:
            out[k] = cc.random_like(v, seed + j)
    return {'deltas': out, 'notes': 'random same-norm of ' + patch.get('notes', '')}


def default_frames(n=8, seed=5):
    return frames(LO + LG + LS + [('libero_10', t) for t in range(8)], (0, 1, 2), n, seed=seed)


def write(c, A, B, templates, site='vlm2', fr=None, prot=0.1, alpha=1.0, C0=None, tok=None):
    """PRIMITIVE concept_write(A, B, site) [closed-form]: one call from texts to a weights-only patch.
    templates: carrier sentences with '{X}' (2-4 is enough; include the task wording you care about); fr: development frames
    (default 8 frames over all suites); site: 'emb' | 'vlm{l}' | 'xkv4' | 'xkv8' | 'xkv8s' | 'xkvL{i}[s]'.
    Returns (patch, C0) -- pass C0 back in to reuse it. Save with concepts_core.save_ckpt (library/weights/apply.py format)."""
    fr = fr if fr is not None else default_frames()
    tok = tok or cc.Tok(c, fr[0])
    vl = [int(site[3:].rstrip('s'))] if site.startswith('vlm') else []
    if C0 is None and site != 'emb':
        C0 = generic_C0(c, tok, frames(LO + LG + LS + [('libero_10', t) for t in range(8)], (0, 1, 2), 32, seed=5),
                        sites_vlm=vl, xk=ODD_IF(site))
    smp, _, _ = pair_samples(c, tok, A, B, templates, fr, ['emb'] + (['xkv'] if site.startswith('xkv') else []) + [f'vlm{l}' for l in vl])
    return concept_write(c, smp, site, C0, prot, alpha), C0


def ODD_IF(site):
    return cc.ODD if site.startswith('xkv') else ()
