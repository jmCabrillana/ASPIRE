"""Spot B with the stall breaker: place_bank5 (lever CLIP 0.3 + executed-motion knobs when stalled), no B adapter. Wrapper."""
import os
from pathlib import Path
os.environ["CLIP"] = "0.3"
exec(compile((Path(__file__).parent / "place_bank5.py").read_text(), str(Path(__file__).parent / "place_bank5.py"), "exec"))
