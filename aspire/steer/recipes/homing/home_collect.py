"""DEVELOPMENT-ONLY data: homing chunks for the robot family. home_collect.py <suite> <n variants> <seed> <k random restarts> <out.npz> <minutes>
In each dev variant: from the native start, then from k random poses reached by arm actions, servo gently to the trained start pose
(proprioception only); label at each saved step = the rest of the homing + the frozen VLA's own chunk predicted at home."""
import sys,random,time
from pathlib import Path
H=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(H),str(H/"library")]
import numpy as np
from scipy.spatial.transform import Rotation as R
from steer.plus import splits
from steer.lab import Lab
from steer.rollout import *
suite,n,seed,K,out,mins=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],float(sys.argv[6])
HP=np.array([-0.2091,-0.0076,1.1715]); HR=R.from_quat([0.9996,0.0001,-0.0287,0.0])
dev=splits()[suite]["robot"]["dev"]
ex=set(sum([random.Random(s).sample(dev,k) for s,k in ((0,6),(1,24),(2,30))],[]))     # kept for simulator evaluation
ids=[i for i in random.Random(seed).sample(dev,len(dev)) if i not in ex][:n]
pol=Policy(); lab=Lab(pol); rng=np.random.default_rng(seed); t0=time.time()
KEYS=("agentview_image","robot0_eye_in_hand_image","robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos")
D={k:[] for k in KEYS}; D.update(act=[],ins=[],var=[],kind=[],left=[])
def err(o,P,Q): return P-o["robot0_eef_pos"],(Q*R.from_quat(o["robot0_eef_quat"]).inv()).as_rotvec()
for c,i in enumerate(ids):
    if time.time()-t0>mins*60: break
    task=load_task(suite,i); env=make_env(task); env.seed(0); env.reset(); o=env.set_init_state(task.init_states[0])
    for _ in range(10): o,*_=env.step(DUMMY_ACTION)
    for k in range(K+1):
        if k:
            P=HP+rng.normal(0,[.03,.02,.03]); Q=R.from_rotvec(rng.normal(0,[.14,.28,.3]))*HR
            for _ in range(18):
                a,b=err(o,P,Q); o,*_=env.step(np.r_[np.clip(a/.05*1.5,-1,1),np.clip(b/.5*2,-1,1),-1].tolist())
            for _ in range(3): o,*_=env.step([0]*6+[-1])
        acts,ob=[],[]
        for s in range(45):
            a,b=err(o,HP,HR)
            if np.linalg.norm(a)<.012 and np.linalg.norm(b)<.04: break
            if s%5==0: ob.append((s,{q:np.array(o[q]) for q in KEYS}))
            u=np.r_[np.clip(a/.05*.8,-.9,.9),np.clip(b/.5*1.2,-.4,.4),-1]; acts.append(u); o,*_=env.step(u.tolist())
        if k==0: print(c,i,"homing steps",s,round(time.time()-t0),flush=True)
        ob.append((s,{q:np.array(o[q]) for q in KEYS}))
        full=np.concatenate([np.array(acts).reshape(-1,7),lab.chunk(o,task.instruction,seed=c*10+k)])
        for s0,x in ob:
            for q in KEYS: D[q].append(x[q])
            D["act"].append(full[s0:s0+50].astype(np.float32)); D["ins"].append(task.instruction); D["var"].append(i); D["kind"].append(k); D["left"].append(s-s0)
    env.close()
np.savez(out,**{k:np.array(v) for k,v in D.items()}); print("saved",len(D["act"]))
