"""Spot B with a place memory: place_bank5 (lever CLIP 0.3 + stall breaker) + PLACE_B = pmB1 (adapter self-distilled from 3 successes
of xb_early on swaps 7 and 9, phase-gated). Wrapper."""
import os
from pathlib import Path
os.environ["CLIP"] = "0.3"; os.environ["PLACE_B"] = "pmB1"
exec(compile((Path(__file__).parent / "place_bank5.py").read_text(), str(Path(__file__).parent / "place_bank5.py"), "exec"))
