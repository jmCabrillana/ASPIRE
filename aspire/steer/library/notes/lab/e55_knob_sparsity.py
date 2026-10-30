"""E55: are the closed-form knobs (E42) carried by a few MLP neurons? Each knob column p (720) of knobs_transport_L0 is a direction
in the output space of expert L0's MLP. Write it with k neurons: p ~ W_down[:, S] a (greedy orthogonal matching pursuit over the
L0 down-projection columns, and over the expert L0 + L1 attention-free residual is not needed: the knob is added at the MLP output).
Report the cosine of the k-neuron reconstruction for k = 1, 4, 16, 64, 256 and the knob gain of the k-neuron version on unseen
transport obs (tasks 5, 7, 9): how many neurons does each knob need?"""
import sys
sys.path[:0] = ['library', '.']
import numpy as np, torch
sys.argv = [sys.argv[0], "0"]
exec(open("library/notes/lab/e42_action_knobs.py").read().split("TRAIN_T, TEST_T")[0])
from steerlib import knobs as KN

K = KN.load("transport", 0)
P = K["P"].to(dev)
W = layers(p, "expert")[0].mlp.down_proj.weight.float()          # (720, n_neurons)
print("down_proj", tuple(W.shape), flush=True)
Wn = W / W.norm(dim=0, keepdim=True)
TE = phase_obs([5, 7, 9], "transport")
STEP = torch.tensor([0.08, 0.08, 0.05, 0.3, 0.3, 0.3, 1.0, 0.3], device=dev)


def omp(y, k):
    S, r = [], y.clone()
    for _ in range(k):
        S.append(int((Wn.T @ r).abs().argmax()))
        A = W[:, S]
        a = torch.linalg.lstsq(A, y[:, None]).solution[:, 0]
        r = y - A @ a
    return A @ a, S


def gain(v, k):
    out = []
    for i in range(0, len(TE), 16):
        b = bb(TE[i:i + 16])
        out.append((feats(run(b, 0, v)) - feats(run(b, 0, torch.zeros_like(v))))[:, k])
    return float(torch.cat(out).mean() / STEP[k])


for k, name in enumerate(K["features"]):
    y = P[:, k] * STEP[k]
    row = []
    for n in (1, 4, 16, 64, 256):
        yh, S = omp(y, n)
        row.append(f"k={n}: cos {float(torch.nn.functional.cosine_similarity(yh, y, dim=0)):.2f} gain {gain(yh, k):.2f}")
    print(f"{name:5s} full gain {gain(y, k):.2f} | " + " | ".join(row), flush=True)
