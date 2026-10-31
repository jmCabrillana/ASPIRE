"""Spot B with a place memory, ROUND 2: place_bank5 (lever CLIP 0.3 + stall breaker) + PLACE_B = pmB2 (adapter self-distilled from
13 successes: 3 of the adapter-free controller xb_early + 10 of its round-1 student xb_pm, swaps 7 and 9, dev eps 0-19; phase-gated)."""
from pathlib import Path
import os
os.environ["CLIP"] = "0.3"; os.environ["PLACE_B"] = "pmB2"
exec(compile((Path(__file__).parent / "place_bank5.py").read_text(), str(Path(__file__).parent / "place_bank5.py"), "exec"))
