#!/usr/bin/env python3
"""Self-imitation / demonstration baseline (no steering): train a LoRA adapter on successful episodes (the frozen VLA's own,
or replayed demonstrations with --files).
Same recipe as the library's self-distilled adapters: rank 8 on the action expert's q/v projections, 300 steps, lr 1e-4.

  selfimit_train.py --obs <run folder with episode_<n>.npz> --episodes 3,7 --out <path without extension>
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE)]
import torch  # noqa: E402

from steer import lora  # noqa: E402
from steer.lab import Lab  # noqa: E402
from steer.rollout import Policy  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--obs", help="run folder with episode_<n>.npz")
p.add_argument("--episodes", help="episode numbers in --obs")
p.add_argument("--files", nargs="*", default=[], help="episode files (e.g. replayed demonstrations)")
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=300)
a = p.parse_args()
policy = Policy()
lab = Lab(policy)
paths = [str(Path(a.obs) / f"episode_{e}.npz") for e in map(int, a.episodes.split(","))] if a.episodes else []
eps = [lab.load(f) for f in paths + a.files]
eps = [e for e in eps if e.success]
ad = lora.attach(policy, targets=("q_proj", "v_proj"), where="expert", rank=8)
torch.manual_seed(0)
losses = lora.train(policy, ad, eps, steps=a.steps, lr=1e-4, log_every=max(a.steps // 4, 1))
lora.save(ad, a.out + ".pt")
json.dump({"where": "expert", "rank": 8, "targets": ["q_proj", "v_proj"], "steps": a.steps, "n_success_episodes": len(eps),
           "n_chunks": sum(len(e) for e in eps), "final_loss": sum(losses[-20:]) / max(len(losses[-20:]), 1)},
          open(a.out + ".json", "w"), indent=1)
print("saved", a.out)
