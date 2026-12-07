"""PROGRAMMED BIAS one-demo entry (E116): one 720-number vector on the expert residual after layer 7, fitted to the demo. Same harness as adapt_assoc.py (E112): the task is written into the frozen VLA as 8 rank-one edits of the expert's
cross-attention value projections, key = the instruction's own word values (closed form), value = 320 numbers per layer fitted
to the demonstration(s). 0 episodes. Compare with --entry demolora (rank-8 LoRA, ~150k numbers) and adapt.py v8."""
from __future__ import annotations

import subprocess
from pathlib import Path

LIB = Path(__file__).resolve().parent
PY = str(LIB.parent / ".venv" / "bin" / "python")
MODE = "all"
KIND = "vec"


def adapt(env):
    demos = list(env.demos)
    if not demos:
        return "none"
    out = env.workdir / "assoc"
    r = subprocess.run([PY, str(LIB / "tools" / "compile_assoc.py"), "--out", str(out), "--instr", env.instruction,
                        "--mode", MODE, "--kind", KIND] + [str(d) for d in demos], cwd=LIB.parent, capture_output=True, text=True)
    if r.returncode != 0:
        env.log(f"assoc failed: {r.stderr[-400:]}")
        return "none"
    return str(out) + "_program.py"
