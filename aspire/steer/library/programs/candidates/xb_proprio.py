"""E88 in closed loop (MECHANISM CHECK, uses the trained twin's reference place point = task id; not a general entry): spot B, no
place adapter, endpoint lever toward the memory goal, and instead of the executed-motion stall breaker the proprio eef position the
policy sees is shifted by FRAC x (memorised place point - hand) while holding and > 5 cm from the goal. Wrapper on place_bank7."""
import importlib.util
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ["EARLY"] = "0"; os.environ["PLACE_B"] = ""; os.environ["CLIP"] = "0.3"
FRAC = float(os.environ.get("FRAC", "0.5"))
DESCRIPTION = "spot B: endpoint lever + proprio shift toward the memorised place point (mechanism check)"
N_ACTION_STEPS = 10
s = importlib.util.spec_from_file_location("pb7_xp", HERE / "place_bank7.py"); B = importlib.util.module_from_spec(s); s.loader.exec_module(B)


def setup(ctx):
    B.setup(ctx)
    base = ctx.task.suite.replace("_swap", "")
    ctx.memory["ref_place"] = np.load(HERE.parents[1] / "references" / f"{base}__{ctx.task.task_id}.npz")["place"]


def program(t, obs, internals, ctx):
    out = B.program(t, obs, internals, ctx)
    st = ctx.memory
    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    if st.get("goal") is not None and st.get("hold", 0) >= 20 and np.linalg.norm(st["goal"] - eef[:2]) > 0.05:
        e = eef.copy(); e[:2] += FRAC * (st["ref_place"][:2] - eef[:2])
        obs["robot0_eef_pos"] = e.astype(np.asarray(obs["robot0_eef_pos"]).dtype)
        if not st.get("px_logged"):
            st["px_logged"] = True; ctx.log("proprio_shift", {"t": t, "frac": FRAC})
    return out


def on_step(t, obs, action, ctx):
    return B.on_step(t, obs, action, ctx)


def on_end(result, ctx):
    B.on_end(result, ctx)
