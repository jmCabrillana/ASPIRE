"""Cream-cheese finder from the wrist camera (colour rule + pinhole model of wristloc.py; image + proprioception only)."""
import numpy as np
from scipy import ndimage
from steerlib.wristloc import F, CX, CY, CAMX, CAMZ, yaw


def mask(obs):
    v = obs["robot0_eye_in_hand_image"][::-1, ::-1].astype(int)[:213]; r, g, b = v[..., 0], v[..., 1], v[..., 2]
    m = ndimage.binary_opening((b - r > 14) & (b > 70), iterations=1); lab, n = ndimage.label(ndimage.binary_dilation(m, iterations=2))
    if not n: return None
    s = ndimage.sum(m, lab, range(1, n + 1)); return (lab == 1 + int(np.argmax(s))) & m if s.max() > 60 else None


def pix2world(obs, u, v, top=0.905):
    h = np.asarray(obs["robot0_eef_pos"], float); s = (h[2] + CAMZ - top) / F
    q, l = -(v - CY) * s + CAMX, (u - CX) * s; a = yaw(obs["robot0_eef_quat"])
    return h[:2], q, l, a


def locate(obs, yaw0, top=0.92):
    """centre (x, y), long-axis angle, fraction of the box seen (touching the lower border = cut)"""
    m = mask(obs)
    if m is None: return None
    ys, xs = np.nonzero(m); h, q, l, a = pix2world(obs, xs.mean(), ys.mean(), top); a = a - yaw0; C, S = np.cos(a), np.sin(a)
    P = np.cov(np.c_[-(ys - ys.mean()), (xs - xs.mean())].T); w, V = np.linalg.eigh(P); ax = V[:, 1]
    return dict(xy=h + np.array([C * q - S * l, S * q + C * l]), hq=(q, l), axis=float(np.arctan2(ax[1], ax[0])), cut=bool(ys.max() > 208), n=len(ys))
