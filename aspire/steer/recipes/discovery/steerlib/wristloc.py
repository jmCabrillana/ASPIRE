"""Locate a known object from the wrist camera, metrically (camera image + proprioception only, no simulator state).
Pinhole model of the LIBERO eye-in-hand camera (sensor calibration): fov 75 deg, 5 cm in front of the hand axis, ~9 cm above the
grip site, looking along the fingers. Template scale follows from the camera height, so one template from the object's own
training scene (knowledge/object_templates.npz 'wrist') is enough.
  obj_xy, ncc = wristloc.locate(obs, tpl)      # world xy of the object's centre
"""
import cv2
import numpy as np

F, CX, CY, CAMX, CAMZ = 128 / np.tan(np.deg2rad(37.5)), 127.5, 127.5, 0.05, 0.09
VMAX = 213                                     # below: the fingers / hand


def yaw(q):
    x, y, z, w = q
    return np.arctan2(2 * (x * y + z * w), 1 - 2 * (y * y + z * z))


YAW0 = None


def locate(obs, t, yaws=(-20, -10, 0, 10, 20), yaw0=0.0):
    img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])[:VMAX]
    h = np.asarray(obs["robot0_eef_pos"], float)
    patch = t["patch"].astype(np.uint8)
    sc = (float(t["z"]) + CAMZ) / (h[2] + CAMZ)
    best = (-1, 0, 0)
    bg = np.median(np.concatenate([patch[0], patch[-1], patch[:, 0], patch[:, -1]]), 0)
    P0 = cv2.resize(patch, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    if min(P0.shape[:2]) < 5 or P0.shape[0] >= img.shape[0] or P0.shape[1] >= img.shape[1]:
        return None, -1.0, None
    for a in yaws:
        H, W = P0.shape[:2]
        P = cv2.warpAffine(P0, cv2.getRotationMatrix2D((W / 2 - .5, H / 2 - .5), a, 1.0), (W, H), borderMode=cv2.BORDER_REPLICATE)
        r = cv2.matchTemplate(img.astype(np.float32), P.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        y, x = np.unravel_index(int(np.argmax(r)), r.shape)
        if r[y, x] > best[0]:
            best = (float(r[y, x]), x + float(t["cx"]) * sc, y + float(t["cy"]) * sc)
    n, u, v = best
    s = (h[2] + CAMZ) / F
    q, l = -(v - CY) * s + CAMX, (u - CX) * s              # forward (+x at yaw0), left (+y at yaw0)
    a = yaw(obs["robot0_eef_quat"]) - yaw0
    C, S = np.cos(a), np.sin(a)
    # hand yaw sign: the wrist view's up direction is the hand x axis rotated by a
    return h[:2] + np.array([C * q - S * l, S * q + C * l]), n, (u, v)
