"""concepts lens: core of the CONCEPT ATLAS and of the primitive concept_write(A, B, site).

All edits here are CLOSED-FORM (no optimiser): built from frozen weights + offline activations of development frames.

Sites (names used everywhere):
  emb            token-embedding rows of A's span tokens := rows of the aligned B tokens (context-free alias)
  vlm{l}         VLM layer l MLP down_proj, MEMIT-style least squares: at A's span tokens, add the residual difference
                 h_B^{l+1} - h_A^{l+1} (aligned B tokens, same frame, template), protecting generic token statistics C0
  xkv{L}[s]      expert cross-attention k_proj/v_proj at odd layers L (these re-project the VLM's cached K/V), least squares
                 map of A-span keys/values (and, with 's', the state token's) onto the B-sentence ones; generalises
                 route.redirect / repair retarget from one frame + one sentence to many frames and templates
Update rule (all non-emb sites):  dW = alpha * R^T K (lam C0 + K^T K)^-1,   K [n, d_in] sample inputs, R [n, d_out] wanted
output changes, C0 [d_in, d_in] mean second moment of generic inputs, lam = prot * n.  prot -> 0: min-norm exact fit on the
samples; prot large: changes nothing that looks like a generic token.
Pure tensor functions (memit, emb_rows, random_like, align_span, span_of, scores) are CPU-tested in test_concepts.py.
"""
import json
import numpy as np
import torch

EMB = 'model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight'
ODD = (1, 3, 5, 7, 9, 11, 13, 15)
SCALE = np.array([0.03, 0.03, 0.03, 0.3, 0.3, 0.3, 0.5, 0.05], np.float32)


def p_vlm_down(l):
    return f'model.vlm_with_expert.vlm.model.text_model.layers.{l}.mlp.down_proj.weight'


def p_xkv(i, w):
    return f'model.vlm_with_expert.lm_expert.layers.{i}.self_attn.{w}_proj.weight'


# ---------------------------------------------------------------- pure functions

def memit(W, K, R, C0, prot=0.1, alpha=1.0):
    """dW [out,in] with dW k_i ~= r_i on samples, damped on the generic second moment C0.
    W only gives shape/dtype; K [n,in], R [n,out], C0 [in,in]."""
    K, R, C0 = K.double(), R.double(), C0.double()
    n = K.shape[0]
    A = prot * n * C0 + K.T @ K
    A = A + 1e-6 * A.diagonal().mean() * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    X = torch.linalg.solve(A, K.T @ R)          # [in, out]  (A symmetric)
    return (alpha * X.T).to(W.dtype)


def emb_rows(E, a_ids, b_ids):
    """Row substitution E[a] := E[b] for aligned token ids (skips identical ids and repeated a). Returns a delta like E."""
    D = torch.zeros_like(E)
    done = set()
    for a, b in zip(a_ids, b_ids):
        a, b = int(a), int(b)
        if a == b or a in done:
            continue
        D[a] = E[b] - E[a]
        done.add(a)
    return D


def random_like(delta, seed):
    """Dense Gaussian with the same Frobenius norm (per matrix)."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(delta.shape, generator=g, dtype=torch.float32)
    nrm = float(delta.float().norm())
    return (v * (nrm / max(float(v.norm()), 1e-12))).to(delta.dtype) if nrm > 0 else torch.zeros_like(delta)


def align_span(nA, nB):
    """B index for each of A's nA span tokens: last -> last (head noun), others proportional."""
    if nA == 1:
        return [nB - 1]
    return [int(round(k * (nB - 1) / (nA - 1))) for k in range(nA)]


def span_of(ids_x, ids_s):
    """Token span [p, q) of the filled value in ids_x, by common prefix/suffix with the same template filled by a sentinel."""
    p = 0
    while p < min(len(ids_x), len(ids_s)) and ids_x[p] == ids_s[p]:
        p += 1
    s = 0
    while s < min(len(ids_x), len(ids_s)) - p and ids_x[-1 - s] == ids_s[-1 - s]:
        s += 1
    return p, len(ids_x) - s


def feats(a):
    from weightlib.eval import features
    return features(a) / SCALE


def write_scores(fA, fB, fP):
    """fA/fB/fP [n,8] standardised features (frozen A text, frozen B text, edited A text).
    rec  = pooled projection of the edit's move on the B-minus-A gap (1 = reaches B's plan along the gap)
    e42  = 1 - |P-B|^2/|A-B|^2 pooled; gap = mean squared gap (E42 units, comparable with drift)."""
    g = fB - fA
    d = fP - fA
    den = float((g * g).sum())
    return dict(rec=float((d * g).sum() / max(den, 1e-12)), e42=1 - float(((fP - fB) ** 2).sum()) / max(den, 1e-12),
                gap=float((g * g).mean()), move=float((d * d).mean()))


def drift(f0, f1):
    return float(((f1 - f0) ** 2).mean())


# ---------------------------------------------------------------- model-side helpers

class Tok:
    """Language token ids / prefix positions of an instruction (cached by text)."""

    def __init__(self, core, obs0):
        self.c, self.o, self.cache = core, obs0, {}

    def __call__(self, text):
        if text not in self.cache:
            from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
            b = self.c.batch([(self.o, text)])
            t, m = b[OBS_LANGUAGE_TOKENS][0], b[OBS_LANGUAGE_ATTENTION_MASK][0].bool()
            self.cache[text] = (t[m].tolist(), m.nonzero().flatten().tolist(), t.shape[0])
        return self.cache[text]

    def span(self, template, value, sentinel='zqx vrk'):
        ids, _, _ = self(template.format(X=value))
        ids_s, _, _ = self(template.format(X=sentinel))
        return span_of(ids, ids_s)

    def prefix_pos(self, text, P):
        """prefix positions of the valid language tokens (list) and of the state token, for prefix length P."""
        ids, npos, L = self(text)
        st = P - 1 - L
        return [st + p for p in npos], P - 1


class Capture:
    """Forward-pre hooks recording the FIRST input of each named module during one batch: {name: [B, T, d] float32 cpu}."""

    def __init__(self, mods):
        self.mods, self.x, self.h = mods, {}, []

    def __enter__(self):
        for nm, m in self.mods.items():
            def f(m, a, nm=nm):
                if nm not in self.x:
                    self.x[nm] = a[0].detach().float().cpu()
            self.h.append(m.register_forward_pre_hook(f))
        return self.x

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def site_modules(c, vlm_res=(), vlm_down=(), xkv=()):
    """Modules for: VLM residual entering layer l (input_layernorm of l; l=0 = embeddings), VLM MLP-down input at l,
    expert k/v input at odd layer i (= the VLM K/V cache of layer i, post-RoPE keys)."""
    m = {}
    for l in vlm_res:
        m[f'res{l}'] = c.vl[l].input_layernorm
    for l in vlm_down:
        m[f'down{l}'] = c.vl[l].mlp.down_proj
    for i in xkv:
        m[f'k{i}'] = c.xl[i].self_attn.k_proj
        m[f'v{i}'] = c.xl[i].self_attn.v_proj
    return m


def capture(c, items, mods, bs=40, seed=0):
    """Run items (obs, text) and return actions [n,50,7] and {name: list of per-item [T,d] tensors}."""
    acts, out = [], {k: [] for k in mods}
    for i in range(0, len(items), bs):
        it = items[i:i + bs]
        with Capture(mods) as x:
            acts.append(c.run(it, seed=seed, bs=len(it)))
        for k in mods:
            out[k] += list(x[k])
    return np.concatenate(acts), out


def apply_patch(pol, patch):
    """Add a {'deltas': {...}} patch in place; returns undo()."""
    params = dict(pol.named_parameters())
    saved = []
    with torch.no_grad():
        for k, v in patch['deltas'].items():
            p = params[k]
            saved.append((p, p.detach().clone()))
            p.add_(v.to(p.device, p.dtype))

    def undo():
        with torch.no_grad():
            for p, s in saved:
                p.copy_(s)
    return undo


def save_ckpt(patch, path, notes=''):
    torch.save({'deltas': {k: v.detach().cpu().contiguous() for k, v in patch['deltas'].items()}, 'grow': [],
                'notes': notes or patch.get('notes', '')}, path)


def patch_norm(patch):
    return float(sum(float(v.float().norm()) ** 2 for v in patch['deltas'].values()) ** .5)


def patch_size(patch):
    return int(sum(int(v.count_nonzero()) for v in patch['deltas'].values()))


def dumps(x):
    return json.dumps(x, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
