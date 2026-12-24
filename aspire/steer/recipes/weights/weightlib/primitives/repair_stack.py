"""repair lens: compose weight-edit primitives into ONE checkpoint (apply.py format).
stack(patches) sums `deltas` on shared parameters and concatenates `grow` lists (appended SwiGLU units of different patches are
independent units, so concatenation is exact composition). Null input -> empty patch. Undo through apply.py is exact (tested)."""
import torch


def stack(patches, notes=""):
    deltas, grow, ns = {}, [], []
    for p in patches:
        if p is None:
            continue
        for k, v in p.get("deltas", {}).items():
            v = v.float().cpu()
            deltas[k] = deltas[k] + v if k in deltas else v.clone()
        grow += [dict(g) for g in p.get("grow", [])]
        ns.append(p.get("notes", ""))
    return {"deltas": deltas, "grow": grow, "notes": notes or " + ".join(ns)}


def scaled(p, s):
    """same patch with deltas and appended-unit down columns multiplied by s (s=0 -> no effect)."""
    return {"deltas": {k: v * s for k, v in p.get("deltas", {}).items()},
            "grow": [dict(g, down=g["down"] * s) for g in p.get("grow", [])], "notes": f"{p.get('notes','')} x{s}"}


def random_like(p, seed=0):
    """same-support, same-norm dense random replacement of every delta and every appended down column (gates kept), a matched control."""
    g = torch.Generator().manual_seed(seed)
    rnd = lambda v: (lambda r: r * (v.norm() / r.norm().clamp_min(1e-12)))(torch.randn(v.shape, generator=g, dtype=torch.float32))
    return {"deltas": {k: rnd(v.float()) for k, v in p.get("deltas", {}).items()},
            "grow": [dict(gr, down=rnd(gr["down"].float())) for gr in p.get("grow", [])], "notes": f"random_like({p.get('notes','')})"}


class SafeParams:
    """CPU named_parameters() over the frozen safetensors (only the requested names are loaded)."""
    PATH = "/home/jm/.cache/huggingface/hub/models--lerobot--smolvla_libero/snapshots/1611e7bf8e0769ca05e39c7604fdee32a96dd82d/model.safetensors"

    def __init__(self, names):
        from safetensors import safe_open
        f = safe_open(self.PATH, "pt")
        keys = set(f.keys())
        self.p = {}
        for n in names:
            k = n if n in keys else n.replace("model.", "", 1)
            self.p[n] = torch.nn.Parameter(f.get_tensor(k).float(), requires_grad=False)

    def named_parameters(self):
        return iter(self.p.items())
