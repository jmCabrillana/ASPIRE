"""Recording manifest, phase-stratified subsample and strict development loader."""

from functools import lru_cache
import re
import json
from pathlib import Path
from collections import Counter
import numpy as np
from .design import design, BASES, PHASES, ROOT, episode

KEYS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
)
# First manipulated object and first destination, by registry task id.
OBJECTS = [
    ["bowl"] * 8,
    [
        "alphabet soup",
        "cream cheese",
        "salad dressing",
        "bbq sauce",
        "ketchup",
        "tomato sauce",
        "butter",
        "milk",
    ],
    [
        "drawer",
        "bowl",
        "wine bottle",
        "drawer",
        "bowl",
        "plate",
        "cream cheese",
        "stove",
    ],
    [
        "alphabet soup",
        "cream cheese",
        "stove",
        "bowl",
        "white mug",
        "book",
        "white mug",
        "alphabet soup",
    ],
]
DESTS = [
    ["plate"] * 8,
    ["basket"] * 8,
    ["none", "stove", "cabinet", "drawer", "cabinet", "stove front", "bowl", "none"],
    ["basket", "basket", "stove", "drawer", "plate", "caddy", "plate", "basket"],
]


def language():
    """Registry and instruction fields only. Never open simulator states."""
    from libero import benchmark, get_libero_path

    root = Path(get_libero_path("bddl_files"))
    result = {}
    for base in BASES:
        t = benchmark.get_benchmark_dict()[base + "_lan"]()
        for i in range(8):
            u = t.get_task(i)
            text = (root / u.problem_folder / u.bddl_file).read_text()
            alt = re.search(r"\(:language\s+([^)]*)\)", text)[1].strip()
            result[base + str(i)] = [u.language, alt]
    return result


def label(path, base, s, t, e, split, words):
    with np.load(path, allow_pickle=False) as d:
        times = d["t"].astype(int) - 1
        a = d["actions"]
        p = d["robot0_eef_pos"]
        gap = abs(d["robot0_gripper_qpos"]).mean(1)
        success = bool(d["success"])
        instruction = str(d["instruction"])
        assert np.array_equal(times, np.arange(0, len(a), 10))
        assert p.shape == (len(times), 3)
        assert instruction == words[int(s.endswith("_lan"))]
    j = BASES.index(base)
    meta = dict(
        base=base,
        suite=s,
        task=t,
        episode=e,
        split=split,
        success=success,
        object=OBJECTS[j][t],
        destination=DESTS[j][t],
        instruction=instruction,
        other=words[int(not s.endswith("_lan"))],
        steps=len(a),
        m2_validation=base == "libero_10" and t == 4 and e >= 4,
    )
    rows = []
    for i, q in enumerate(times.tolist()):
        future = a[q : q + 10]
        previous = a[q - 1, 6] > 0 if q else False
        closing = bool(not previous and (future[:, 6] > 0).any())
        opening = bool(previous and (future[:, 6] < 0).any())
        holding = bool(previous and 0.004 < gap[i] < 0.033)
        if opening:
            phase = "release"
        elif closing or (previous and not holding):
            phase = "grasp"
        elif holding:
            phase = "transport"
        else:
            phase = "reach"
        # Offset to the next observed close/open transition, if one occurs.
        # Diagnostic of trajectory intent, not a labelled object location.
        transition = np.flatnonzero((a[q:, 6] > 0) != previous)
        target_i = (
            min((q + int(transition[0]) + 5) // 10, len(p) - 1)
            if len(transition)
            else None
        )
        offset = (p[target_i] - p[i]).tolist() if target_i is not None else [None] * 3
        measured = (p[i + 1] - p[i]).tolist() if i + 1 < len(p) else [None] * 3

        def first(mask):
            return int(mask.argmax()) if mask.any() else None

        rows.append(
            dict(
                **meta,
                chunk=i,
                t=q + 1,
                phase=phase,
                holding=holding,
                impending_close=closing,
                aperture=float(gap[i]),
                hand=p[i].tolist(),
                offset=offset,
                measured10=measured,
                executed_d10=(future[:, :3].clip(-1, 1).sum(0) * 0.0095).tolist(),
                executed_n=len(future),
                close_at=first(future[:, 6] > 0),
                open_at=first(future[:, 6] < 0),
            )
        )
    return rows


def sample(episodes, n=2400):
    """Take first frame and transitions preferentially, fill short episodes from same split."""
    rng = np.random.default_rng(813)
    chosen = []
    for split in ("train", "test"):
        pool = [r for r in episodes if r[0]["split"] == split]
        target = round(n * len(pool) / len(episodes))
        # Each episode contributes up to 10 rows initially. Round robin by phase.
        selected, rest = [], []
        for rr in pool:
            buckets = [[r for r in rr[1:] if r["phase"] == p] for p in PHASES]
            for b in buckets:
                rng.shuffle(b)
            order = [rr[0]]
            while any(buckets):
                for b in buckets:
                    if b:
                        order.append(b.pop())
            selected.extend(order[:10])
            rest.extend(order[10:])
        rng.shuffle(rest)
        selected.extend(rest[: max(0, target - len(selected))])
        assert len(selected) == target
        chosen.extend(selected)
    for i, r in enumerate(chosen):
        r["id"] = i
    return chosen


def manifest():
    words = language()
    rr = []
    for base, s, t, n, split in design():
        for e in range(n):
            rr.append(
                label(episode(s, t, e), base, s, t, e, split, words[base + str(t)])
            )
    sampled = sample(rr)
    for name, data in (
        ("observations", sampled),
        (
            "episodes",
            [
                dict(
                    suite=r[0]["suite"],
                    task=r[0]["task"],
                    episode=r[0]["episode"],
                    success=r[0]["success"],
                    chunks=len(r),
                    steps=r[0]["steps"],
                    split=r[0]["split"],
                )
                for r in rr
            ],
        ),
    ):
        path = ROOT / (name + ".jsonl")
        with path.open("x") as f:
            for x in data:
                print(json.dumps(x, allow_nan=False), file=f)
    print(
        "raw",
        sum(map(len, rr)),
        "selected",
        len(sampled),
        "successes",
        sum(r[0]["success"] for r in rr),
    )
    print(Counter((r["split"], r["phase"]) for r in sampled))


def rows():
    return [
        json.loads(line)
        for line in (ROOT / "observations.jsonl").read_text().splitlines()
    ]


@lru_cache(maxsize=8)
def _load(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in KEYS}


def item(r, other=False):
    d = _load(episode(r["suite"], r["task"], r["episode"]))
    return ({k: d[k][r["chunk"]] for k in KEYS}, r["other" if other else "instruction"])


def split_mask(rr):
    return np.array([r["split"] == "train" and not r["m2_validation"] for r in rr])


def atomic_npz(path, **data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(path)


if __name__ == "__main__":
    manifest()
