"""PLACE-MEMORY BANK v9 = place_bank8 with a 5 cm DEADBAND on the feedback lever and no release lever (held-out: the lever took swap
0 from 0 to 9/30 where the memory overshoots by 4-8 cm, but swap 8 from 23 to 13/30 where the memory lands ~3 cm from the plate-centre
goal; contact anywhere on the plate counts). Wrapper."""
import os
from pathlib import Path
os.environ.setdefault("LEVER_DEAD", "0.05")
exec(compile((Path(__file__).parent / "place_bank8.py").read_text(), str(Path(__file__).parent / "place_bank8.py"), "exec"))
