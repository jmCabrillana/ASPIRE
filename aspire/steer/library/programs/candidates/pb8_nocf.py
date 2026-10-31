"""place_bank8 without the counterfactual-scene reach (CF=0): ablation. Wrapper."""
import os
from pathlib import Path
os.environ["CF"] = "0"
exec(compile((Path(__file__).parent / "place_bank8.py").read_text(), str(Path(__file__).parent / "place_bank8.py"), "exec"))
