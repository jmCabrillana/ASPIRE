"""Image-only object positions for the pick correction."""
import numpy as np
from scipy import ndimage
from steerlib import scene

def dark_upright(img, win=(84, 150, 96, 132), thr=110, z=0.90):
    """Foot (x, y) on the table of a dark upright object (bottle) in a RAW agentview frame, or None. Window in the upright view."""
    v = img[::-1].astype(int); m = v[win[0]:win[1], win[2]:win[3]].sum(-1) < thr
    m = ndimage.binary_opening(m, np.ones((1, 5)))                # removes the thin shadow line of the bowl rim
    lab = scene.largest(m, 60)
    if lab is None: return None
    ys, xs = np.nonzero(lab); foot = ys.max()
    return scene.backproject((np.median(xs) + win[2], 255 - (foot + win[0])), z)[:2]
