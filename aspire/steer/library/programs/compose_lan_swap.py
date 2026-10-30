"""COMPOSITION TEST on an unseen task combination (paper target 3): a swapped layout (*_swap task T) given the PARAPHRASED
instruction of the same task (spatial_lan T, from notes/lab/lan_instructions.json) - a paraphrase x layout combination that no
development experiment used. The success check depends only on the layout. Library entries combined:
  language: canon_v16 rewrite (general rule, twin excluded)      layout: the self-distilled adapter for the swap (E50)
MODE: para (paraphrase only = the frozen VLA's situation), adapter (paraphrase + adapter), canon (rewrite only),
canon_adapter (rewrite + adapter). ADAPTER from adapters/registry.json for the swap task."""
import importlib.util
import json
import os
from pathlib import Path

from steer import lora

HERE = Path(__file__).resolve().parent
LIB = HERE.parents[1]
MODE = os.environ.get("MODE", "canon_adapter")
DESCRIPTION = f"composition test: paraphrase x swapped layout, mode {MODE}"
N_ACTION_STEPS = 10
_spec = importlib.util.spec_from_file_location("canon_v16_c", HERE / "canon_v16.py")
V = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(V)


def setup(ctx):
    base = ctx.task.suite.replace("_swap", "")
    para = json.loads((LIB / "notes" / "lab" / "lan_instructions.json").read_text())[base + "_lan"][ctx.task.task_id]
    ctx.instruction = para
    if MODE.startswith("canon"):
        ctx.instruction = V.rewrite(para, (base, ctx.task.task_id), ctx.log)
    ctx.log("instruction", {"paraphrase": para, "given": ctx.instruction, "mode": MODE})
    if MODE.endswith("adapter"):
        reg = json.loads((LIB / "adapters" / "registry.json").read_text())[f"{ctx.task.suite}:{ctx.task.task_id}"]
        meta = json.loads((LIB / "adapters" / f"{reg['adapter']}.json").read_text())
        ad = lora.attach(ctx.policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"])
        lora.load(ad, LIB / "adapters" / f"{reg['adapter']}.pt")
        ctx.memory["ad"] = ad


def on_end(result, ctx):
    if "ad" in ctx.memory:
        lora.detach(ctx.policy, ctx.memory["ad"])
