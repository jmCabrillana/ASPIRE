"""SELF-DISTILLED adapter (E50 recipe) for spatial_swap 5: rank-8 expert q/v LoRA, 300 steps, trained on all 10 self-generated
successes in development episodes 0-19 (dest_swap_kb teacher eps 0-19: 8; round-1 student kbdistil_swap5 eps 0-9: 2). The
program only attaches the adapter. Dev evidence (other adapters of the same recipe): swap 5 round 2 (5 successes) 4/10 unseen,
multi-task adapter 6/10; spatial_swap 2 (6 successes) 9/10 dev, 28/30 held-out."""
import json
from pathlib import Path

from steer import lora

DESCRIPTION = "VLA + LoRA adapter self-distilled from 10 self-generated successes (dest_swap_kb eps 0-19 + round-1 student) on spatial_swap 5"
N_ACTION_STEPS = 10
NAME = "kbdistil_all_swap5_expert"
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
