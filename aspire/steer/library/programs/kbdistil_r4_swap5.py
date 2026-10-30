"""ROUND 4 of iterated self-distillation, spatial_swap 5: rank-8 expert q/v LoRA (500 steps) on 29 self-generated successes in dev
eps 0-19: the 20 of round 3 + 9 from the verified round-3 student kbdistil_r3_swap5 (18/30 held-out) itself. Adapter only."""
import json
from pathlib import Path

from steer import lora

DESCRIPTION = "VLA + round-4 self-distilled adapter (29 self-generated successes), spatial_swap 5"
N_ACTION_STEPS = 10
NAME = "kbdistil_r4_swap5_expert"
AD = Path(__file__).resolve().parents[2] / "adapters"


def setup(ctx):
    meta = json.loads((AD / f"{NAME}.json").read_text())
    ads = [lora.attach(ctx.policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"])]
    lora.load(ads[0], AD / f"{NAME}.pt")
    ctx.memory["adapters"] = ads
    ctx.log("adapter", {"name": NAME})


def on_end(result, ctx):
    for a in ctx.memory.get("adapters", []):
        lora.detach(ctx.policy, a)
