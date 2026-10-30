"""STEERING x ADAPTER combination (E50): dest_swap_kb (closed-form knob lever, tracked offset, feedback) with a LoRA adapter
distilled from kb's OWN self-generated successes attached for the episode. The adapter moves the VLA's destination by itself
(~65% of the lever shift offline, E50) and the effects add (E45), so the lever dose is scaled by LEVER_SCALE (default 0.35 =
the complement). Env: KBA_ADAPTER (library/adapters/<name>), LEVER_SCALE (0 = adapter alone, 1 = full lever + adapter)."""
import importlib.util
import json
import os
from pathlib import Path

from steer import lora

HERE = Path(__file__).resolve().parent
AD = HERE.parents[1] / "adapters"
NAME = os.environ.get("KBA_ADAPTER", "kbdistil_swap2_expert")
SCALE = float(os.environ.get("LEVER_SCALE", "0.35"))
os.environ["GAIN"] = str(1.0 / SCALE) if SCALE > 0 else "1e9"
_spec = importlib.util.spec_from_file_location("kb_base", HERE / "dest_swap_kb.py")
kb = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(kb)
DESCRIPTION = f"kb + distilled adapter ({NAME}), lever scaled {SCALE}"
N_ACTION_STEPS = 10


def setup(ctx):
    kb.setup(ctx)
    meta = json.loads((AD / f"{NAME}.json").read_text())
    sites = ["vlm", "expert"] if meta["where"] == "both" else [meta["where"]]
    ads = [lora.attach(ctx.policy, targets=tuple(meta["targets"]), where=w, rank=meta["rank"]) for w in sites]
    lora.load(lora.Adapter(slots=[s for a in ads for s in a.slots]), AD / f"{NAME}.pt")
    ctx.memory["adapters"] = ads
    ctx.log("adapter", {"name": NAME, "lever_scale": SCALE})


def program(t, obs, internals, ctx):
    return kb.program(t, obs, internals, ctx)


def on_step(t, obs, action, ctx):
    return kb.on_step(t, obs, action, ctx)


def on_end(result, ctx):
    for a in ctx.memory.get("adapters", []):
        lora.detach(ctx.policy, a)
