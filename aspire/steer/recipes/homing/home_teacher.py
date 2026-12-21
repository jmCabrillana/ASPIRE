"""DEVELOPMENT-ONLY data generator: servo the hand to the trained start pose (proprioception only), then hand over to the frozen VLA.
Needs STEER_INTERNAL unset. Never used for evaluation."""
import numpy as np
from scipy.spatial.transform import Rotation as R
HOME_P = np.array([-0.2091, -0.0076, 1.1715]); HOME_R = R.from_quat([0.9996, 0.0001, -0.0287, 0.0])
def program(t, obs, internals, ctx): return []
def on_step(t, obs, action, ctx):
    m = ctx.memory
    if m.get("done"): return None
    ep = HOME_P - obs["robot0_eef_pos"]; er = (HOME_R * R.from_quat(obs["robot0_eef_quat"]).inv()).as_rotvec()
    if t == 1: ctx.log("start", [np.linalg.norm(ep), np.linalg.norm(er)])
    if (np.linalg.norm(ep) < 0.012 and np.linalg.norm(er) < 0.04) or t > 45:
        m["done"] = True; ctx.log("home", [t, np.linalg.norm(ep), np.linalg.norm(er)]); print("home", t, np.linalg.norm(ep), np.linalg.norm(er))
        ctx.vla._queues["action"].clear(); return np.r_[np.zeros(6), -1.0]
    return np.r_[np.clip(ep / 0.05 * 1.5, -1, 1), np.clip(er / 0.5 * 2.0, -1, 1), -1.0]
