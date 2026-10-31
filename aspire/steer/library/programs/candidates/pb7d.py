"""place_bank7 with DOWN_R = 5 cm. Wrapper."""
import os
from pathlib import Path
os.environ["DOWN_R"] = "0.05"
exec(compile((Path(__file__).parent / "place_bank7.py").read_text(), str(Path(__file__).parent / "place_bank7.py"), "exec"))
