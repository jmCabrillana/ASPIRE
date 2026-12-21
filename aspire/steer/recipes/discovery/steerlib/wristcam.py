"""Pinhole model of the wrist camera (sensor calibration): world point <-> wrist VIEW pixel, given hand position and yaw."""
import numpy as np
from .wristloc import F, CX, CY, CAMX, CAMZ, yaw, YAW0


def cam(obs):
    h = np.asarray(obs["robot0_eef_pos"], float); x, y, z, w = obs["robot0_eef_quat"]
    from scipy.spatial.transform import Rotation
    H = Rotation.from_quat([x, y, z, w]).as_matrix()      # hand axes in the world (z axis = pointing direction)
    return h, H


def project(obs, X):
    h, H = cam(obs); c = h - CAMZ * H[:, 2] + CAMX * H[:, 0]
    d = (np.atleast_2d(X) - c) @ H                          # hand frame: x forward, y, z out
    return np.c_[CX + SY * F * d[:, 1] / d[:, 2], CY - F * d[:, 0] / d[:, 2]]


def ray(obs, u, v, z):
    h, H = cam(obs); c = h - CAMZ * H[:, 2] + CAMX * H[:, 0]
    d = H @ np.array([-(v - CY) / F, SY * (u - CX) / F, 1.0])
    return (c + (z - c[2]) / d[2] * d)[:2]


SY = -1.0


def blob(obs, xy, ztop):
    """Lateral centre (along the finger axis) of the object below the hand, from the wrist view: the non-floor component at the expected pixel.
    Returns (world xy of the component's mid column at height ztop, width in m, pixels) or None."""
    import cv2
    img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])[:195].astype(np.float32)
    px = img.reshape(-1, 3); g = px.mean(1); sat = px.max(1) - px.min(1)
    fl = px[(sat < 45) & (g > 110)]
    if len(fl) < 800:
        return None
    med = np.median(fl, 0); d = np.linalg.norm(img - med, axis=2); br = img.mean(2) - med.mean()
    m = ((d > 60) & ~((br > 0) & (sat.reshape(img.shape[:2]) < 30))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m[185:, :70] = 0; m[185:, 186:] = 0        # fingers
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    u, v = project(obs, np.r_[xy, ztop])[0]; best = None
    for i in range(1, n):
        if st[i, 4] < 150:
            continue
        ys, xs = np.nonzero(lab == i); dd = np.min(np.hypot(xs - u, ys - v))
        if best is None or dd < best[0]:
            best = (dd, i, xs, ys)
    if best is None or best[0] > 30:
        return None
    _, i, xs, ys = best
    if xs.min() <= 1 or xs.max() >= 254:
        return None
    a, b = np.percentile(xs, [1, 99]); mid = (a + b) / 2; vm = float(np.clip(np.median(ys), 0, 200))
    p = ray(obs, mid, vm, ztop); h, H = cam(obs)
    w = (b - a) / F * (h[2] + CAMZ - ztop)
    return p, float(w), (float(mid), vm)
