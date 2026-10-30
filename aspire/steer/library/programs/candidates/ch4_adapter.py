"""STEERING x ADAPTER with a hybrid: carry_handback4 (VLA picks, program carries above the tracked destination, virtual-frame
hand-back so the VLA aligns/descends itself, nudge-and-retry) with a self-distilled swap adapter attached for the whole episode
(CH4_ADAPTER, default the spatial_swap 4 adapter). The adapter re-memorised the new place point (E52), which should agree with the
hand-back's virtual frame and make the VLA's own final approach start from inside its descent capture radius (E61)."""
import importlib.util
import json
import os
from pathlib import Path

from steer import lora

HERE = Path(__file__).resolve().parent
AD = HERE.parents[1] / "adapters"
NAME = os.environ.get("CH4_ADAPTER", "kbdistil_all_swap4_expert")
_spec = importlib.util.spec_from_file_location("ch4_base", HERE / "carry_handback4.py")
ch4 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ch4)
DESCRIPTION = f"carry_handback4 + self-distilled adapter {NAME}"
N_ACTION_STEPS = 10


def setup(ctx):
    ch4.setup(ctx)
    meta = json.loads((AD / f"{NAME}.json").read_text())
    ad = lora.attach(ctx.policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"])
    lora.load(ad, AD / f"{NAME}.pt")
    ctx.memory["ad"] = ad


def program(t, obs, internals, ctx):
    return ch4.program(t, obs, internals, ctx)


def on_step(t, obs, action, ctx):
    return ch4.on_step(t, obs, action, ctx)


def on_end(result, ctx):
    lora.detach(ctx.policy, ctx.memory["ad"])
