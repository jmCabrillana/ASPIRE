"""Spot-B test (session 4): place_bank2 with a wider lever clip (CLIP 0.3): for spot B there is no place-memory adapter, so the
feedback lever alone moves the destination from the frozen plan to the memory's goal. Wrapper."""
import os
from pathlib import Path
os.environ["CLIP"] = "0.3"
exec(compile((Path(__file__).parent / "place_bank2.py").read_text(), str(Path(__file__).parent / "place_bank2.py"), "exec"))
