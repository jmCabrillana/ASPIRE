"""PLACE-MEMORY BANK v11 = place_bank8 where, on the place-memory path, the found-plate lever acts only AFTER the memory's own placing
attempt has stalled (the descend assist fired): held-out the lever was needed on swap 0 (memory overshoots) but cost on swap 8
(memory lands by itself: 22-23/30 without, 9-16 with). Wrapper."""
import os
from pathlib import Path
os.environ.setdefault("LEVER_AFTER_STALL", "1")
exec(compile((Path(__file__).parent / "place_bank8.py").read_text(), str(Path(__file__).parent / "place_bank8.py"), "exec"))
