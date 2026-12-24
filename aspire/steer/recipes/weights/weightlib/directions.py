"""Residual-space contrasts and compatible columns from the discovery split."""

import numpy as np
import torch
from .attribute import layers
from .dataset import ROOT, rows, split_mask, atomic_npz, PHASES
from .collect import check_base
from .eval import Evaluator


def main():
    rr = rows()
    fit = split_mask(rr)
    ev = Evaluator()
    check_base(ev)
    x = np.empty((len(rr), 73728), np.float16)
    delta = np.empty_like(x)
    seen = np.zeros(len(rr), bool)
    for f in sorted((ROOT / "act").glob("*.npz")):
        with np.load(f) as d:
            ids = d["ids"]
            seen[ids] = True
            sign = np.array(
                [-1 if rr[i]["suite"].endswith("_lan") else 1 for i in ids]
            )[:, None]
            x[ids] = d["post"]
            delta[ids] = sign * (d["other_post"].astype("f") - d["post"])
    if not seen.all():
        raise ValueError("incomplete activations")
    phase = np.array([r["phase"] for r in rr])
    success = np.array([r["success"] for r in rr])
    with np.load(ROOT / "writers.npz") as d:
        jac = d["all_jacobian"]
    out = {}
    off = 0
    gen = torch.Generator(device="cuda").manual_seed(415)
    for i, m in enumerate(layers(ev.core)):
        w = m.mlp.down_proj.weight.float()
        sel = slice(off, off + w.shape[1])
        a = torch.as_tensor(x[:, sel], device=w.device, dtype=torch.float32)
        dx = torch.as_tensor(delta[:, sel], device=w.device, dtype=torch.float32)
        residual = a @ w.T
        train = residual[fit]
        centered = train - train.mean(0)
        # Power iteration on a randomized range, then exact SVD of small matrix.
        q = torch.randn(len(w), 10, generator=gen, device=w.device)
        for _ in range(5):
            q = torch.linalg.qr(centered.T @ (centered @ q)).Q
        _, s, vh = torch.linalg.svd(centered @ q, full_matrices=False)
        pcs = vh[:3] @ q.T
        vs = [*pcs, dx[fit].mean(0) @ w.T]
        labels = ["pc1", "pc2", "pc3", "paraphrase_minus_original"]
        for p in PHASES:
            mask = fit & (phase == p)
            if (mask & success).any() and (mask & ~success).any():
                vs.append(
                    residual[mask & success].mean(0) - residual[mask & ~success].mean(0)
                )
                labels.append(p + "_success_minus_failure")
        raw = torch.stack(vs)
        directions = torch.nn.functional.normalize(raw)
        # J_act = J_residual W. Recover J_residual in least squares.
        b = torch.as_tensor(jac[sel], device=w.device)
        j = torch.linalg.solve(
            w @ w.T + 1e-6 * torch.eye(len(w), device=w.device), w @ b
        )
        writers = directions @ w
        downstream = directions @ j
        fields = dict(
            direction=directions,
            norm=raw.norm(dim=1),
            eigen_frac=s[:3].square() / centered.square().sum(),
            projection=writers,
            effect=downstream,
            drive=(a[fit].abs().mean(0) * writers),
            wording_drive=(dx[fit].mean(0) * writers),
        )
        if i % 16 < 15:
            nxt = layers(ev.core)[i + 1].mlp
            fields["next_gate_cos"] = (
                directions
                @ torch.nn.functional.normalize(nxt.gate_proj.weight.float()).T
            )
            fields["next_up_cos"] = (
                directions @ torch.nn.functional.normalize(nxt.up_proj.weight.float()).T
            )
        out[f"l{i}_labels"] = labels
        out.update({f"l{i}_{k}": v.cpu().numpy() for k, v in fields.items()})
        off += w.shape[1]
    atomic_npz(ROOT / "directions.npz", **out)
    print("peak", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
