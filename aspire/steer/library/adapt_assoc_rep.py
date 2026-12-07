"""WEIGHT-PROGRAMMED entry with v8's data (E115): replay the demo open-loop on 12 initial states (adaptation-only data generator,
as adapt.py v7/v8), then write the task as instruction -> value associations (8 rank-one edits of the expert's cross-attention
v_proj, 2560 fitted numbers; steerlib/wprog.py) fitted on demo + successful replays. Same data as v8, programmed structure."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

LIB = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB))
import adapt as v8  # noqa: E402

PY = str(LIB.parent / ".venv" / "bin" / "python")
MODE = "all"
STEPS = 300


def adapt(env):
    demos = list(env.demos)
    if not demos:
        return "none"
    tpl = (LIB / "programs" / "templates" / "replay_program.py").read_text()
    wins = []
    for i, d in enumerate(demos):
        eps = list(range(i, v8.REPLAY_EPS, len(demos)))
        rp = env.workdir / f"replay_{i}.py"
        rp.write_text(tpl.replace("DEMO_PATH", str(d)).replace("ADAPTER_PATH", "").replace("NOISE_STD", "0"))
        wins += v8._wins(env, env.run(str(rp), eps, save_obs=True))
    env.log(f"assoc_rep: {len(wins)} replay successes")
    out = env.workdir / "assoc"
    r = subprocess.run([PY, str(LIB / "tools" / "compile_assoc.py"), "--out", str(out), "--instr", env.instruction, "--mode",
                        MODE, "--steps", str(STEPS)] + [str(x) for x in demos + wins], cwd=LIB.parent, capture_output=True,
                       text=True)
    if r.returncode != 0:
        env.log(f"assoc failed: {r.stderr[-400:]}")
        return "none"
    return str(out) + "_program.py"
