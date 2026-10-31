"""pick_place7 with memory C round 2 (pmC2: 3 successes). Wrapper."""
import os
from pathlib import Path
os.environ["PLACE_C"] = "pmC2"
exec(compile((Path(__file__).parent / "pick_place7.py").read_text(), str(Path(__file__).parent / "pick_place7.py"), "exec"))
