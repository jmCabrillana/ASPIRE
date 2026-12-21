"""Slot bridge: partner words for an (object, destination) pair never trained together. Works on any "put the X on/in the Y" instruction.

    b = bridge.specs(ctx)          # {'reach': Router spec, 'carry': Router spec, 'partner_dest', 'partner_obj'}
    R = Router(vlm); ctx.patch(vlm, 'forward', R.forward); R.spec = b['reach'] until the lift, then b['carry']
"""
from __future__ import annotations
import json, re
from pathlib import Path
import torch

TRAINED = Path(__file__).resolve().parents[1] / "knowledge" / "trained_instructions.json"
CROSS = list(range(1, 16, 2))                                   # odd layers: the expert cross-attends to the prefix there
PAT = re.compile(r"^put the (.+?) (on top of|on|in) the (.+)$")


def partners(instruction: str) -> tuple[str, str, str | None, str | None]:
    """(object, destination, a destination trained with this object, an object trained with this destination). Same preposition first."""
    X, prep, Y = PAT.match(instruction.lower().strip()).groups()
    tr = [m.groups() for m in (PAT.match(s.lower().strip()) for s in json.loads(TRAINED.read_text())) if m]
    if any(x == X and y == Y for x, _, y in tr):
        return X, Y, None, None                                  # a trained pair: nothing to bridge
    d = sorted(((p != prep, y) for x, p, y in tr if x == X)); o = sorted(((p != prep, x) for x, p, y in tr if y == Y))
    return X, Y, (d[0][1] if d else None), (o[0][1] if o else None)


def specs(ctx) -> dict:
    m = ctx.vla.model.vlm_with_expert; tok = m.processor.tokenizer
    emb = m.get_vlm_model().text_model.get_input_embeddings()

    def E(w):
        i = tok(" " + w)["input_ids"]; assert len(i) == 1, f"{w}: needs a single-token noun"
        return emb(torch.tensor([i], device=emb.weight.device))[0, 0].detach() * emb.weight.shape[1] ** .5
    X, Y, pd, po = partners(ctx.instruction)
    T = [tok.decode([i]).strip() for i in tok(ctx.instruction + "\n")["input_ids"]]
    last = max(i for i, w in enumerate(T) if w == Y.split()[-1]); xs = X.split(); x1 = T.index(xs[-1]); x0 = x1 - len(xs) + 1
    return {"partner_dest": pd, "partner_obj": po,
            "reach": None if pd is None else {"swap": {last: E(pd.split()[-1])}, "layers": CROSS},
            "carry": None if po is None else {"hide": list(range(x0, x1)), "swap": {x1: E(po.split()[-1])}, "layers": CROSS}}
