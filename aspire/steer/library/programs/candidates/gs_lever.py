"""goal_swap teacher (session 4): place_bank5 with NO stored memory (NOMEM: goal scenes are outside the spatial place memories)
and no nearest-memory start: plate search (E76, works on goal scenes) -> feedback lever + stall breaker + executed-motion descent
toward the found plate. The VLA picks with its own skill. Wrapper."""
import os
from pathlib import Path
os.environ["NOMEM"] = "1"; os.environ["NEAREST"] = "0"; os.environ["SCENE_MIN"] = "0"; os.environ.setdefault("LEVER_EARLY", "1")
exec(compile((Path(__file__).parent / "place_bank5.py").read_text(), str(Path(__file__).parent / "place_bank5.py"), "exec"))
