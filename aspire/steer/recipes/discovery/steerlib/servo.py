"""Servo on activations: a feedback controller whose only output is a vector at action-expert L0 (early knobs, R03/E49).
Every replan: predict the VLA's own next 10 steps, compute the wanted displacement from proprioception and an image-derived goal,
write the difference through the closed-form knobs. The executed actions stay the VLA's own output."""
from __future__ import annotations
import numpy as np, torch
from scipy.spatial.transform import Rotation as Ro
from steerlib import knobs, scene

ROT = 0.11                                             # rad per summed rotation-action unit (least squares on own rollouts)

def plate_xy(img, win=(150, 212, 90, 155), z=0.905):
    """Centre of the pink-rimmed plate (x, y) from a RAW agentview frame: colour mask inside a window (rows, cols of the upright view)."""
    v = img[::-1].astype(int); s = v[win[0]:win[1], win[2]:win[3]]
    r, g, b = s[..., 0], s[..., 1], s[..., 2]
    m = ((r - g > 25) & (abs(g - b) < 14)) | ((abs(r - b) < 14) & (r > 150))
    ys, xs = np.nonzero(scene.largest(m, 100))
    px = ((xs.min() + xs.max()) / 2 + win[2], 255 - ((ys.min() + ys.max()) / 2 + win[0]))
    return scene.backproject(px, z)[:2]


class Servo:
    """command(): P-controller in the space of the next 10 executed steps. The dose is chosen by LOOK-AHEAD: the VLA's own chunk is
    predicted for a batch of candidate vectors under the flow noise of the coming act() call, and the closest to the wish is kept."""

    W = np.array([100, 100, 100, 1.0, 1.0, 1.0, 1.0])            # error weights: cm, rotation units, gripper

    def __init__(self, ctx, phase="transport", rot=True, search=2):
        self.K = knobs.load(phase, 0, "early"); self.P = self.K["P"].numpy()
        self.vec, self.seed, self.ctx, self.rot, self.search = None, 0, ctx, rot, search
        knobs.install(ctx, 0, lambda: self.vec)

    @torch.no_grad()
    def look(self, obs, C):
        """Features (len(C), 7) of the next 10 steps for knob commands C (len, 7)."""
        p = self.ctx.policy; n = len(C); dev = next(p.policy.parameters()).device
        b = p.policy._prepare_batch(p.pre(p.batch(obs, self.ctx.instruction)))
        b = {k: (v.expand(n, *v.shape[1:]) if torch.is_tensor(v) and v.ndim and v.shape[0] == 1 else v) for k, v in b.items()}
        self.vec = torch.tensor(np.asarray(C) @ self.P.T, dtype=torch.float32)[:, None, :]
        torch.manual_seed(self.seed)
        noise = p.policy.model.sample_noise((1, 50, p.policy.config.max_action_dim), dev).expand(n, -1, -1).clone()
        a = p.policy._get_action_chunk(b, noise)
        a = p.post(a.reshape(-1, a.shape[-1])).reshape(n, 50, -1).float().cpu().numpy()[:, :10]
        self.vec = None
        return np.c_[np.clip(a[..., :3], -1, 1).sum(1) * 0.0095, a[..., 3:6].sum(1), a[..., 6].mean(1)]

    def command(self, obs, dpos, R_goal=None, grip=None, sign=1.0):
        """dpos: wanted displacement (m) in the next 10 steps; R_goal: orientation to keep. Returns (wanted, natural, expected)."""
        want = np.zeros(7); want[:3] = dpos; want[6] = 0.95 if grip is None else grip
        hold = R_goal is not None and self.rot
        if hold:
            R = Ro.from_quat(obs["robot0_eef_quat"]); want[3:6] = np.clip((R_goal * R.inv()).as_rotvec() / ROT, -3, 3)
        w = self.W.copy(); w[3:6] = w[3:6] if hold else 0
        nat = self.look(obs, np.zeros((1, 7)))[0]
        cost = lambda f: np.abs((f - want) * w).sum(-1)
        best_c, best_f = np.zeros(7), nat
        for _ in range(self.search):
            d = want - best_f
            if not hold: d[3:6] = 0
            C = [best_c + s * d for s in (0.3, 0.5, 0.75, 1.0, 1.4)]
            g = d.copy(); g[3:6] = 0; C += [best_c + s * g for s in (0.5, 1.0)]
            F = self.look(obs, C); i = int(cost(F).argmin())
            if cost(F[i]) >= cost(best_f): break
            best_c, best_f = C[i], F[i]
        self.vec = torch.tensor(sign * best_c @ self.P.T, dtype=torch.float32)
        torch.manual_seed(self.seed)
        return want, nat, best_f
