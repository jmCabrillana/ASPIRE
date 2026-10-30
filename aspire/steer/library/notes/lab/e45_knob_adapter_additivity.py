"""E45: STEERING x ADAPTER ADDITIVITY. Do the closed-form knobs (E42, computed on the frozen VLA) keep working when a LoRA
adapter is attached, and does the adapter's own effect survive a knob push? Per adapter (stored in library/adapters/):
 - knob gain matrix diag / max off-diagonal with the adapter attached (same P as the frozen model) on unseen-task obs;
 - interaction on the 8 features: f(adapter + knob) - f(base) vs [f(adapter) - f(base)] + [f(knob) - f(base)]
   (additivity error relative to the size of the two effects).
Observations: transport phase, trained spatial tasks 5, 7, 9 (E42 TEST)."""
import sys, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
sys.argv = [sys.argv[0], "0"]
exec(open("library/notes/lab/e42_action_knobs.py").read().split("TRAIN_T, TEST_T")[0])
from steer import lora

TE = phase_obs([5, 7, 9], "transport")
STEP = torch.tensor([0.08, 0.08, 0.05, 0.3, 0.3, 0.3, 1.0, 0.3], device=dev)
P = torch.load("library/directions/knobs_transport_L0.pt")["P"].to(dev)
W = P.shape[0]


def F(v):
    out = []
    for i in range(0, len(TE), 16):
        out.append(feats(run(bb(TE[i:i + 16]), 0, v)))
    return torch.cat(out)


def attach(name):
    meta = json.load(open(f"library/adapters/{name}.json"))
    sites = ["vlm", "expert"] if meta["where"] == "both" else [meta["where"]]
    ads = [lora.attach(policy, targets=tuple(meta["targets"]), where=w, rank=meta["rank"]) for w in sites]
    merged = lora.Adapter(slots=[s for a in ads for s in a.slots]); lora.load(merged, f"library/adapters/{name}.pt")
    return ads


f_base = F(torch.zeros(W, device=dev))
knob_eff = {k: F(P[:, k] * STEP[k]) - f_base for k in range(8)}
for name in ("sp1_one_expert", "sp1_one_vlm", "swap4_all_both", "selftrain_libero_spatial_lan__0"):
    ads = attach(name)
    try:
        f_ad = F(torch.zeros(W, device=dev))
        ad_eff = (f_ad - f_base)
        G = np.zeros((8, 8)); add_err = []
        for k in range(8):
            f_both = F(P[:, k] * STEP[k])
            G[k] = ((f_both - f_ad).mean(0) / STEP).cpu().numpy()
            joint = f_both - f_base; pred = ad_eff + knob_eff[k]
            add_err.append(float((joint - pred).norm(dim=1).mean() / ((ad_eff.norm(dim=1) + knob_eff[k].norm(dim=1)).mean())))
        print(f"{name:34s} adapter effect |df| per feature (mean abs) {np.round(ad_eff.abs().mean(0).cpu().numpy(), 3)}")
        print(f"   knob diag with adapter {np.round(np.diag(G), 2)}  max off-diag {np.abs(G - np.diag(np.diag(G))).max():.2f}")
        print(f"   additivity error per knob (|joint - (adapter + knob)| / (|adapter| + |knob|)) {np.round(add_err, 2)}", flush=True)
    finally:
        for a in ads:
            lora.detach(policy, a)
