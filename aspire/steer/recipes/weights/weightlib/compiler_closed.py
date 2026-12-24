"""compiler lens · CLOSED-FORM pass: spec statements -> one weights-only patch {"deltas", "grow", "notes"} (library/weights/apply.py).

Statements (all closed-form or hand-designed; nothing here is trained):
  edit(path)             an existing weights-only checkpoint (e.g. ckpt/wp2_bratio.pt, a lens_dial dial)       [as built by its lens]
  alias(A, B)            embedding-row alias: rows of word A's tokens := rows of word B's tokens (equal token counts required;
                         EXACT for every sentence where A occurs, context-free, so it collides with every other use of A) [hand-designed]
  scale_heads(heads, g)  lesion_core head gain (e.g. release dial E1h12 x3 = head 15*17+12)                    [hand-designed]
  stack(p1, p2, ...)     repair_stack.stack: sums deltas, concatenates appended units                           [exact composition]
Embedding rows come from the frozen safetensors on CPU (repair_stack.SafeParams), so the pass needs no GPU.
"""
import torch
from weightlib.primitives.repair_stack import stack, SafeParams

EMB = "model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight"
TOKENIZER = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(TOKENIZER)
    return _tok


def word_ids(word, tok=None):
    """token ids of ' word' as it appears inside a sentence (leading space)."""
    tok = tok or tokenizer()
    return tok(" " + word.strip(), add_special_tokens=False)["input_ids"]


def alias(A, B, emb=None, tok=None, model=None):
    """rows(A) := rows(B). emb: (vocab, d) tensor (default: the model's embedding if given, else the frozen safetensors)."""
    a, b = word_ids(A, tok), word_ids(B, tok)
    if len(a) != len(b):
        raise ValueError(f"alias needs equal token counts: {A!r} {a} vs {B!r} {b}")
    if emb is None and model is not None:
        emb = dict(model.named_parameters())[EMB].detach().float().cpu()
    if emb is None:
        emb = SafeParams([EMB]).p[EMB].data
    d = torch.zeros_like(emb, dtype=torch.float32)
    for i, j in zip(a, b):
        d[i] = emb[j].float() - emb[i].float()
    return {"deltas": {EMB: d}, "grow": [], "notes": f"alias({A}->{B}) rows {a}:={b}"}


def edit(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def compile_closed(statements, **kw):
    """statements: list of (name, args) -> stacked patch."""
    parts = []
    for name, args in statements:
        if name == "edit":
            parts.append(edit(*args))
        elif name == "alias":
            parts.append(alias(*args, **kw))
        elif name == "scale_heads":
            from weightlib.primitives import lesion_core as L
            heads, g = args
            parts.append(L.build(kw["model"], heads=tuple(heads), head_gain=g))
        else:
            raise ValueError(f"unknown closed-form statement {name}")
    notes = " + ".join(p.get("notes", n) for p, (n, _) in zip(parts, statements))
    return stack(parts, notes=notes)


def count(patch):
    """changed (nonzero delta entries) and added (appended-unit weights)."""
    ch = sum(int(v.count_nonzero()) for v in patch.get("deltas", {}).values())
    ad = sum(g["gate"].numel() + g["up"].numel() + g["down"].numel() for g in patch.get("grow", []))
    return {"changed": ch, "added": ad, "total": ch + ad}
