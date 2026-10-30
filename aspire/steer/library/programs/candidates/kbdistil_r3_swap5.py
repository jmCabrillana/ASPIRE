"""ROUND 3 of iterated self-distillation, spatial_swap 5: rank-8 expert q/v LoRA (400 steps) on 20 self-generated successes in dev
eps 0-19: 10 from the teacher dest_swap_kb + round-1 student (= kbdistil_all_swap5 data) and 10 from the verified round-2 student
kbdistil_all_swap5 itself (13/30 held-out). The program only attaches the adapter. Improvement over time from own experience."""
import json
from pathlib import Path

from steer import lora

DESCRIPTION = "VLA + round-3 self-distilled adapter (20 self-generated successes: teacher kb + round-1 student + verified student kbdistil_all_swap5 on dev eps 0-19), spatial_swap 5"
N_ACTION_STEPS = 10
NAME = "kbdistil_r3_swap5_expert"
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
