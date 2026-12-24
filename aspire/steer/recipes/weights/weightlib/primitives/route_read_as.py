"""route lens · primitive `read_as(alignment)` (and its restriction `redirect(A->B)`).

Site: expert cross-attention k_proj and v_proj (320x320 each) at odd expert layers. For each new-wording token i with an
aligned trained token j(i), make the expert read the new token's cached key AND value as it would read the trained token's:
    dW_k = sum_i W_k (kT_j(i) - kN_i) p_i^T / (p_i^T kN_i),   same for W_v with values,
p_i = kN_i (resp. vN_i) with span(protect) removed. kN, kT, vN, vT are the VLM cache vectors of ONE reference frame under the
new and the trained wording (offline activations). Tokens without a match ('only' set) use the phase-rotated own key and their
own value (i.e. fall back to phase_shift). `only` = list of new-token indices to transport (e.g. the replaced words ->
'redirect'); default all language tokens + state. Nothing is fitted; the alignment and the reference frame are the parameters.
"""
import torch
from .route_phase_shift import transport, rope_rotate, pname, align_offsets, _orth_remove  # noqa
import difflib

ODD = (1, 3, 5, 7, 9, 11, 13, 15)


def alignment(new_ids, trained_ids):
    """j(i) for every new token (None if new-only), plus the state token mapped to the trained state token."""
    new_ids, trained_ids = list(map(int, new_ids)), list(map(int, trained_ids))
    tgt = [None] * len(new_ids)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=new_ids, b=trained_ids, autojunk=False).get_opcodes():
        if op in ("equal", "replace"):
            for k in range(i2 - i1):
                tgt[i1 + k] = min(j1 + int(round(k * (j2 - j1) / max(i2 - i1, 1))), j2 - 1) if op == "replace" else j1 + k
    return tgt + [len(trained_ids)]


def changed(new_ids, trained_ids):
    """Indices of new tokens inside 'replace' or 'delete' opcodes (the words that differ)."""
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=list(new_ids), b=list(trained_ids), autojunk=False).get_opcodes():
        if op in ("replace", "delete"):
            out += list(range(i1, i2))
    return out


def build(model, kN, kT, vN, vT, align, protect_k=None, protect_v=None, layers=(3, 7, 11, 15), which="kv", only=None,
          alpha=1.0, ctrl="edit", seed=0):
    """kN/vN {layer:[n,320]} new-wording key/value inputs of the n tokens (language + state, state last);
    kT/vT {layer:[m,320]} trained-wording ones (state last); align: j(i) per new token (alignment()).
    ctrl: 'edit' | 'opp' | 'rand' (dense random, same norm) | 'shuffle' (targets permuted among matched tokens)."""
    params = dict(model.named_parameters())
    n = len(align)
    idx = list(range(n)) if only is None else list(only)
    js = list(align)
    if ctrl == "shuffle":
        g = torch.Generator().manual_seed(seed)
        m = [i for i in range(n - 1) if js[i] is not None]
        perm = torch.randperm(len(m), generator=g).tolist()
        js = list(js)
        for a, b in zip(m, perm):
            js[a] = align[m[b]]
    off = [0.0] * n
    last = 0
    for i, j in enumerate(align):
        last = (j - i) if j is not None else last
        off[i] = last
    deltas = {}
    for i in layers:
        for w in which:
            name = pname(i, w)
            W = params[name].detach().float()
            S, T = (kN, kT) if w == "k" else (vN, vT)
            s = S[i].float().to(W.device)[idx]
            t = []
            for r in idx:
                j = js[r]
                if j is None:
                    t.append(rope_rotate(S[i][r:r + 1].float().to(W.device), torch.tensor([off[r]]), 8)[0] if w == "k"
                             else S[i][r].float().to(W.device))
                else:
                    t.append(T[i][j].float().to(W.device))
            t = torch.stack(t)
            prot = protect_k if w == "k" else protect_v
            m = alpha * transport(W, s, t, None if prot is None else prot[i].float().to(W.device))
            if ctrl == "opp":
                m = -m
            elif ctrl == "rand":
                g = torch.Generator().manual_seed(seed + 1000 + i + (500 if w == "v" else 0))
                v = torch.randn(m.shape, generator=g).to(m)
                m = v * (m.norm() / v.norm()) if m.norm() > 0 else torch.zeros_like(m)
            deltas[name] = m.to(params[name].dtype).cpu()
    return {"deltas": deltas, "grow": [],
            "notes": f"route.read_as layers={list(layers)} which={which} n_tok={len(idx)} alpha={alpha} ctrl={ctrl}"}
