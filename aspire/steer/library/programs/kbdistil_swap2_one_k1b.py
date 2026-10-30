"""ONE-SHOT SELF-DISTILLATION (E50 recipe, sample-efficiency curve): rank-8 expert q/v LoRA, 300 steps, trained on a SINGLE
self-generated success of the internal knob controller dest_swap_kb on spatial_swap 2 (dev episode 3, 16-17 chunks). Both
single-success adapters (k1a: ep 0, k1b: ep 3) are verified to avoid picking the better one. Dev unseen eps 10-19: k1a 5/10, k1b 8/10."""
import json
from pathlib import Path

from steer import lora

DESCRIPTION = "VLA + adapter self-distilled from ONE success of dest_swap_kb (spatial_swap 2, dev episode 3)"
N_ACTION_STEPS = 10
NAME = "se_swap2_k1b"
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
