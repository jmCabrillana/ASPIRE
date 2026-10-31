"""goal_lan 3 composition (open_knob_place.py) with the target moved 0.07 m deeper into the drawer (OUT=-0.07 along the pull). Wrapper."""
import os
from pathlib import Path
os.environ["OUT"] = "-0.07"
exec(compile((Path(__file__).parent / "open_knob_place.py").read_text(), str(Path(__file__).parent / "open_knob_place.py"), "exec"))
