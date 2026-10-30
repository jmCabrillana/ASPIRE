"""Apply a stored COMPOSITE ('Frankenstein') model for the episode (steer/composite.py): weight deltas (merged adapters, edits,
transplants), adapters and steering, all undone after the episode. COMPOSITE = library/composites/<name>.pt.
E59: swap2_swap5_merged = sum of the weight deltas of the self-distilled adapters for spatial_swap 2 and 5 (offline: reproduces
0.90-0.92 of the lever shift on both tasks vs 0.48-0.67 for each adapter alone)."""
import os
from pathlib import Path

from steer.composite import Composite

DESCRIPTION = "stored composite model (merged adapters / edits / steering) applied for the episode"
N_ACTION_STEPS = 10
NAME = os.environ.get("COMPOSITE", "swap2_swap5_merged")


def setup(ctx):
    Composite.load(Path(__file__).resolve().parents[2] / "composites" / f"{NAME}.pt").apply(ctx)
    ctx.log("composite", NAME)
