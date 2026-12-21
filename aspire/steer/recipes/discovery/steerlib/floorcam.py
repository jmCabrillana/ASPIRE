"""Agentview camera of the LIBERO FLOOR scenes (sensor calibration; checked against trained grasp points, see JOURNAL).
View pixels = the raw image rotated 180 deg (what the VLA sees). World z = 0 is the floor."""
import numpy as np
from scipy.spatial.transform import Rotation
POS = np.array([0.8965773716836134, 0.0, 0.65])
R = Rotation.from_quat([0.3432307541370392, 0.3432314395904541, 0.6182177424430847, 0.6182166934013367]).as_matrix() @ np.diag([1, -1, -1])
F = 128 / np.tan(np.radians(22.5))


def project(X):
    c = (np.atleast_2d(X) - POS) @ R
    return np.c_[127 - F * c[:, 0] / c[:, 2], 128 + F * c[:, 1] / c[:, 2]]


def ground(u, v, z=0.0):
    d = R @ np.array([(127 - u) / F, (v - 128) / F, 1.0])
    return (POS + (z - POS[2]) / d[2] * d)[:2]
