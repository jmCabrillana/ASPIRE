"""PICK FIX x PLACE BANK (session 4): cf_reach.py (counterfactual trained-layout agentview for the first CF_K=6 reach chunks, layout
retrieved by instruction (BY_INSTR) or scene key) composed with place_bank7.py (memory C learned on this layout) (decided on the REAL first frame: plate spot, known
layout, plate search, nearest memory + lever + stall breaker). For layouts where objects moved elsewhere bias the reach (swap 1)."""
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("CF_K", "6"); os.environ.setdefault("BY_INSTR", "1")
DESCRIPTION = "counterfactual-scene reach + place-memory bank"
N_ACTION_STEPS = 10
def _mod(name):
    s = importlib.util.spec_from_file_location(f"{name}_pp", HERE / f"{name}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
R = _mod("cf_reach"); B = _mod("place_bank7")


def setup(ctx):
    B.setup(ctx); R.setup(ctx)


def program(t, obs, internals, ctx):
    out = B.program(t, obs, internals, ctx)      # decides on the real frame first
    R.program(t, obs, internals, ctx)            # then (early reach only) swaps in the counterfactual scene image
    return out


def on_step(t, obs, action, ctx):
    R.on_step(t, obs, action, ctx)
    return B.on_step(t, obs, action, ctx)


def on_end(result, ctx):
    B.on_end(result, ctx)
