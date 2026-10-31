"""Spot-B chained curriculum, round 2 (session 4): place_bank2 with the B place memory = chainB1 (adapter distilled from 9
UNSUCCESSFUL lever-steered carries of round 1 that got within 10 cm of the B goal; phase-gated) + the feedback lever (CLIP 0.3)."""
import os
from pathlib import Path
os.environ["CLIP"] = "0.3"; os.environ["PLACE_B"] = "chainB1"
exec(compile((Path(__file__).parent / "place_bank2.py").read_text(), str(Path(__file__).parent / "place_bank2.py"), "exec"))
