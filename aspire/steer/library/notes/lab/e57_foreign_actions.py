"""E57: why does self-distillation work on internal-controller data (kb) but not on program-carry hybrid data (carry_handback2)?
Frozen VLA's flow-matching loss (SmolVLA training loss, fixed seeds) on the training chunks of each data set, split by phase
(reach = before the grasp, carry = holding): high loss = actions the policy would not produce = hard to distil with a small adapter.
Data: spatial_swap 4 successes of dest_swap_kb (the 6 used for kbdistil_all_swap4) vs carry_handback2 successes (session 1 data of
swap4_all_both); plus trained spatial 4 frozen successes (rec10) as the in-distribution reference."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A
from steer import lora

policy, lab, _ = A.load()
vla = policy.policy


def losses(files):
    eps = [lab.load(f) for f in files]
    eps = [e for e in eps if e.success]
    out = {"reach": [], "carry": []}
    for ep in eps:
        q = ep.data["robot0_gripper_qpos"][:, 0]
        for i, b in enumerate(lora.examples(policy, [type(ep)(ep.data, ep.instruction, ep.success)])):
            pass
        for i in range(len(ep)):
            acts = torch.from_numpy(ep.actions(i, 50)).float()
            if len(acts) == 0:
                continue
            pad = 50 - len(acts)
            b = policy.batch(ep.obs(i), ep.instruction)
            b["action"] = torch.cat([acts, acts[-1:].repeat(pad, 1)]).unsqueeze(0)
            b["action_is_pad"] = torch.tensor([[False] * len(acts) + [True] * pad])
            ls = []
            for seed in range(4):
                torch.manual_seed(seed)
                with torch.no_grad():
                    l, _ = vla.forward(policy.pre(dict(b)))
                ls.append(float(l))
            out["carry" if 0.0005 < q[i] < 0.03 else "reach"].append(np.mean(ls))
    return len(eps), out


files_kb = json.load(open("library/adapters/kbdistil_all_swap4_expert.json"))["episodes"]
files_hb = json.load(open("library/adapters/swap4_all_both.json"))["episodes"]
files_tr = sorted(glob.glob("outputs/programs/rec10/libero_spatial__4/episode_*.npz"))
for name, files in (("trained spatial 4 (frozen VLA)", files_tr), ("swap 4 kb (internal controller)", files_kb),
                    ("swap 4 carry_handback2 (hybrid)", files_hb)):
    n, o = losses(files)
    print(f"{name:34s} {n} eps: frozen-VLA loss reach {np.mean(o['reach']):.3f} (n={len(o['reach'])})  carry {np.mean(o['carry']):.3f} "
          f"(n={len(o['carry'])})", flush=True)
