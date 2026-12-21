"""LoRA that makes the VLA itself servo home: home_train.py <data.npz> <out name> <minutes> [rank] [lr]   (batched flow matching)"""
import sys,time,json
from pathlib import Path
H=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(H),str(H/"library")]
import numpy as np, torch
from steer.lab import Lab
from steer.rollout import Policy
from steerlib.kdadapter import site_attach
f,name,mins=sys.argv[1],sys.argv[2],float(sys.argv[3]); rank=int(sys.argv[4]) if len(sys.argv)>4 else 16; lr=float(sys.argv[5]) if len(sys.argv)>5 else 5e-4
z=np.load(f); D={k:z[k] for k in z.files}; N=len(D["act"]); vs=np.unique(D["var"]); val=set(vs[::10]); 
tr=np.array([i for i in range(N) if D["var"][i] not in val]); va=np.array([i for i in range(N) if D["var"][i] in val and D["left"][i]>0])[:60]
P=Policy(); lab=Lab(P); W=["vlm","expert"]; T=["q_proj","v_proj","o_proj","up_proj","down_proj"]
K=("agentview_image","robot0_eye_in_hand_image","robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos")
HOLD=len(sys.argv)>6      # argv[6]: warm-start adapter; labels become "home, then hold still"
if HOLD:
    A=[]
    for i in range(N):
        a=np.zeros((50,7),np.float32); a[:,6]=-1; n=int(D["left"][i]); a[:n]=D["act"][i][:n]; A.append(a)
    D["act"]=np.stack(A)
def obs(i): return {k:D[k][i] for k in K}
def ev():
    P.policy.eval(); e=[];b=[]
    for i in va:
        n=10; p=lab.chunk(obs(i),str(D["ins"][i]),seed=int(i))[:n]; y=D["act"][i][:n]
        e.append(np.abs((p-y).sum(0))[:6]); b.append(np.abs(y.sum(0))[:6])
    print("  10-step summed-action error xyz/rot",np.mean(e,0).round(3),"| label size",np.mean(b,0).round(3),flush=True)
ads=[site_attach(P,w,T,rank) for w in W]
if HOLD:
    for a,st in zip(ads,torch.load(H/"library/adapters"/f"{sys.argv[6]}.pt")):
        for (_,_,m),(x,y) in zip(a.slots,st): m.A.data.copy_(x.to(m.A.device)); m.B.data.copy_(y.to(m.B.device))
ev()
vla=P.policy
for q in vla.parameters(): q.requires_grad_(False)
ps=[q for a in ads for q in a.parameters()]
for q in ps: q.requires_grad_(True)
opt=torch.optim.AdamW(ps,lr=lr,weight_decay=0); rng=np.random.default_rng(0); t0=time.time(); L=[]; B=16; s=0
print("train",len(tr),"val",len(va),"params",sum(q.numel() for q in ps))
while time.time()-t0<mins*60:
    vla.train(); fr=(time.time()-t0)/(mins*60)
    for g in opt.param_groups: g["lr"]=lr*min(1,(s+1)/50)*(0.5*(1+np.cos(np.pi*fr))+.02)
    ix=rng.choice(tr,B); bs=[]
    for i in ix:
        b=P.batch(obs(i),str(D["ins"][i])); a=D["act"][i]; n=len(a)
        b["action"]=torch.from_numpy(np.concatenate([a,np.repeat(a[-1:],50-n,0)])).float()[None]; b["action_is_pad"]=torch.tensor([[j>=min(n,30) for j in range(50)]]); bs.append(b)
    batch={k:(sum((b[k] for b in bs),[]) if k=="task" else torch.cat([b[k] for b in bs])) for k in bs[0]}
    loss,_=vla.forward(P.pre(batch)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ps,1.); opt.step(); L.append(float(loss)); s+=1
    if s%100==0: print(s,round(time.time()-t0),np.mean(L[-100:]).round(4),flush=True)
    if s%400==0: ev()
vla.eval(); ev()
out=H/"library/adapters"/name
torch.save([[(m.A.detach().cpu(),m.B.detach().cpu()) for _,_,m in a.slots] for a in ads],f"{out}.pt")
json.dump(dict(kind="home",where=W,targets=T,rank=rank,steps=s,lr=lr,data=f,loss=float(np.mean(L[-100:]))),open(f"{out}.json","w")); print("saved",name)
