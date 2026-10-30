"""Attach a stored LoRA adapter that may be restricted to some expert layers ('which' in its json, E69 minimal adapters).
STEER_ADAPTER = library/adapters/<name>. Original instruction; base weights restored after the episode."""
import json
import os
from pathlib import Path

from steer import lora

DESCRIPTION = "stored (possibly layer-restricted) LoRA adapter"
N_ACTION_STEPS = 10
AD = Path(__file__).resolve().parents[2] / "adapters"


def setup(ctx):
    name = os.environ["STEER_ADAPTER"]
    meta = json.loads((AD / f"{name}.json").read_text())
    ad = lora.attach(ctx.policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"], alpha=meta.get("alpha", 16.0), which=meta.get("which"))
    lora.load(ad, AD / f"{name}.pt")
    ctx.memory["ad"] = ad
    ctx.log("adapter", {"name": name, "which": meta.get("which"), "targets": meta["targets"]})


def on_end(result, ctx):
    lora.detach(ctx.policy, ctx.memory["ad"])
