"""Proprio start pose (after the 10 no-op steps) of dev variants: start_poses.py <suite> <family> <n>"""
import sys,random,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from steer.plus import splits
from steer.rollout import *
suite,fam,n=sys.argv[1],sys.argv[2],int(sys.argv[3])
ids=sorted(random.Random(5).sample(splits()[suite][fam]["dev"],n)); P=[]
for i in ids:
    t=load_task(suite,i); t0=time.time(); env=make_env(t); env.seed(0); env.reset(); o=env.set_init_state(t.init_states[0])
    for _ in range(10): o,*_=env.step(DUMMY_ACTION)
    env.close()
    r=np.r_[o["robot0_eef_pos"],quat2axisangle(o["robot0_eef_quat"]),o["robot0_eef_quat"]]; P.append(r)
    print(i,np.round(r,3),t.instruction,round(time.time()-t0,1),flush=True)
P=np.array(P); print("mean",P.mean(0).round(4).tolist()); print("std",P.std(0).round(4).tolist())
