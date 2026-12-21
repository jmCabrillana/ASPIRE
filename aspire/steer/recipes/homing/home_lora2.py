"""Robot start pose repair, internal-only: while the hand is away from the trained start pose at the beginning of the episode
(proprioceptive gate), a LoRA distilled from 'servo home, then frozen VLA' is switched on, so the VLA's own actions bring the hand
home; once home (or after MAX_T steps) it is switched off and the frozen VLA does the task."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from steerlib import kdadapter
NAME="home_s1"; MAX_T=20; TOL_P,TOL_R=0.10,0.10
HP=np.array([-0.2091,-0.0076,1.1715]); HR=R.from_quat([0.9996,0.0001,-0.0287,0.0])
DESCRIPTION=__doc__
def setup(ctx): kdadapter.attach(ctx,NAME); ctx.memory["on"]=True
def program(t,obs,internals,ctx):
    if not ctx.memory["on"]: return []
    p=float(np.linalg.norm(HP-obs["robot0_eef_pos"])); r=float(np.linalg.norm((HR*R.from_quat(obs["robot0_eef_quat"]).inv()).as_rotvec()))
    ctx.log("pose_error",[p,r])
    if (p<(TOL_P if t>1 else 0.03) and r<(TOL_R if t>1 else 0.05)) or t>MAX_T:
        ctx.memory["on"]=False; kdadapter.set_scale(ctx,0.0); ctx.log("home_at",t); print("off",t,round(p,3),round(r,3))
    elif t==1: print("start",round(p,3),round(r,3))
    return []
def on_end(result,ctx): kdadapter.detach(ctx)
