"""PLACE-MEMORY BANK v10 = place_bank8 WITHOUT the release lever (REL_DOSE 0): LIBERO counts contact of the held bowl with the plate
(E54: gripper closed at every success); on swap 8 the v8-only failures were episodes where the release knob opened the gripper at
the success position (v1 without lever: 23/30 held-out, v8: 16/30). Wrapper."""
import os
from pathlib import Path
os.environ.setdefault("REL_DOSE", "0")
exec(compile((Path(__file__).parent / "place_bank8.py").read_text(), str(Path(__file__).parent / "place_bank8.py"), "exec"))
