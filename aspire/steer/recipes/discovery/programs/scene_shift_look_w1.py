"""scene_shift_look with w = 1: the plain scene shift, no extrapolation between velocities (simplest form of the recipe)."""
from pathlib import Path
import numpy as np
_d = Path(__file__).resolve().parent; _d = _d if (_d / "scene_shift_look.py").exists() else _d / "candidates"
exec(compile((_d / "scene_shift_look.py").read_text(), "scene_shift_look", "exec"))
DESCRIPTION = "plain scene shift chosen by look-ahead"
W = 1.0; CANDS = [(min(c[0], 1), c[1], c[2]) for c in CANDS]
