"""pick_place7 with the executed-motion descent radius DOWN_R = 5 cm (plate contact anywhere counts). Wrapper."""
import os
from pathlib import Path
os.environ["DOWN_R"] = "0.05"
exec(compile((Path(__file__).parent / "pick_place7.py").read_text(), str(Path(__file__).parent / "pick_place7.py"), "exec"))
