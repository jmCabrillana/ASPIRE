"""ABLATION of adapt.py v8 (E110/E112): the demonstration(s) compiled with the v8 recipe (shuffled, batched, lr 1e-3), NO episodes.
Separates the recipe from the replay data: demolora = demo + baseline recipe; this = demo + v8 recipe; v8 = demo + 12 replays +
v8 recipe."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapt as v8  # noqa: E402


def adapt(env):
    demos = list(env.demos)
    if not demos:
        return "none"
    return v8._compile(env, demos, "d0", v8.RECIPE_DATA) or "none"
