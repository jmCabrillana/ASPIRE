"""Fixed development design. Paired base and variant share the split."""

from pathlib import Path

ROOT = Path("data")
BASES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TASKS = (0, 1, 2, 3, 4, 5, 6, 7)
TEST = (6, 7)
PHASES = ("reach", "grasp", "transport", "release")


def design():
    for base in BASES:
        for t in TASKS:
            n = (
                4
                if base != "libero_10"
                else (6 if t == 4 else 2 if t in (0, 1, 2) else 3)
            )
            for suffix in ("", "_lan" if base == "libero_10" else "_swap"):
                yield base, base + suffix, t, n, "test" if t in TEST else "train"


def episode(suite, t, e):
    if not 0 <= e <= 19:
        raise ValueError("development recordings only")
    return ROOT / "episodes" / f"{suite}__{t}" / f"episode_{e}.npz"
