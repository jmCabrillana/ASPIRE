"""Weights-only program: loads CHECKPOINT into SmolVLA before the episode, then the VLA runs unmodified (no hooks, no steering,
no instruction or action changes). The driver accepts only this file with the CHECKPOINT line changed."""
CHECKPOINT = "library/checkpoints/NAME.pt"
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "weights"))
import apply as _w
DESCRIPTION = "weights only: " + CHECKPOINT

def setup(ctx):
    _w.apply_ctx(ctx, CHECKPOINT)

def on_end(result, ctx):
    undo = ctx.memory.pop("_weights_undo", None)
    if undo: undo()
