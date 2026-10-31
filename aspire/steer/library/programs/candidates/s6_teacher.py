"""spatial_swap 6 teacher (plate moved onto the stove, ~42 cm from the trained spot): place_bank8 machinery with a goal-only memory
D (plate pixel (92, 142) read off a dev frame, backprojected at z 0.98 -> (-0.204, -0.124)), no adapter, lever + stall breaker +
executed-motion descent, and the counterfactual-scene reach for the pick (CF_GROUPS includes None). Wrapper."""
import os
from pathlib import Path
os.environ["GOAL_XY"] = "-0.204,-0.124"; os.environ["NEAREST"] = "0"; os.environ["CF_GROUPS"] = "C,None"
exec(compile((Path(__file__).parent / "place_bank8.py").read_text(), str(Path(__file__).parent / "place_bank8.py"), "exec"))
