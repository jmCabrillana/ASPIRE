"""Self-contrast guidance per step; in the pick the contrast weights are chosen by look-ahead against the camera estimate of the box."""
import os,json
import numpy as np
from steerlib.contrast import Contrast
from steerlib import bluebox as B
C={"axes":1,"off":[0.012,0.0],"lam":0.02,"sgn":1,"s3w":1.0,"tau":0.05,"wr":1,"cs":[0,1.5,3],"pull":1.0,"reset":3.0,"zlow":1.095,"zup":1.13,"yup":-0.055,"wp":[0.02,-0.10,1.165],"near":0.7,"low":0.2,"rounds":3,"clear":1,"adv":8.0,"advs":1.0,"zhi":1.165,"sink":2.0,"rim":1.19,"aim":1,"tg":[0.012,-0.088,1.125],"aiml":0.0005,"place":1,"drop":[0.02,-0.07,1.195],"rad":0.03}
C.update(json.loads(os.environ.get("CH","{}")))
CC=[0,1,2,3,4,5,6,7,12]; OP=C.get("OP",[3,4,5,10,11])                      # hidden words: keep 'put the cream cheese' / 'open the top drawer and put the inside'
VR=[{"hide":OP},{},{"hide":list(range(13))},{"hide":[0,1,2,3,4,5,6]},{"hide":OP,"phide":list(range(64,128))},{"hide":OP,"phide":list(range(64,128))+[176]}]
V1=[{"hide":OP},{},{"hide":OP,"phide":list(range(64,128))}]
V2=[{"hide":CC},{},{"hide":list(range(7,13))},{"hide":CC,"phide":list(range(64))},{"hide":CC+[10,11]},{"hide":CC,"phide":[176]}]
V3=[{"hide":OP},{},{"hide":[0,1,2,3,4,5,6]},{"hide":OP,"phide":list(range(64))},{"hide":list(range(13))},{"hide":OP,"phide":[176]}]
AX=C.get("AX",[1,2,3,4,5]); STEPS=[-2,-1,-.5,.5,1,2]
A1=[0,.5,1,2,3]; A2=[-1.5,0,1.5] if C["axes"]>1 else [0]
def drawer_open(obs):
    v=obs["agentview_image"][::-1,::-1].astype(float); return v[143:163,135:175].mean()<75
def setup(ctx):
    ctx.memory.update(G=Contrast(ctx),stage=1,sub="a",tb=0,nopen=0,hold=0,box=None,wr=[])
def on_step(t,obs,action,ctx):
    M=ctx.memory; z=obs["robot0_eef_pos"][2]; g=obs["robot0_gripper_qpos"][0]
    M["nopen"]=M["nopen"]+1 if drawer_open(obs) else 0
    M["hold"]=M["hold"]+1 if (action[6]>0 and g>0.004) else 0
    if M["stage"]==1 and M["nopen"]>=3: M["stage"]=2; ctx.log("stage",[2,t])
    elif M["stage"]==2 and M["hold"]>=12 and z>0.96: M["stage"]=3; ctx.log("stage",[3,t,float(g)])
    elif M["stage"]==3 and g<0.003: M["stage"]=2; M["wr"]=[]; ctx.log("lost",t)
def path(obs,P): return obs["robot0_eef_pos"]+np.cumsum(np.clip(P[...,:3],-1,1),-2)*0.0095
def stage1(t,obs,ctx):
    """Open: fixed word-deletion contrast. Hand sank below the handle with the drawer shut -> hide the wrist view until the hand is up again."""
    M,G=ctx.memory,ctx.memory["G"]; G.views=V1; h=obs["robot0_eef_pos"]
    if M["sub"]=="a" and t>35 and h[2]<C["zlow"] and M["nopen"]==0 and C["reset"]: M["sub"]="up"; M["tb"]=t; ctx.log("reset",[t,(h*100).tolist()])
    if M["sub"]=="up" and h[2]>C["zup"] and h[1]<C["yup"] and obs["robot0_gripper_qpos"][0]>0.03: M["sub"]="a"; ctx.log("again",[t,(h*100).tolist()])
    if M["sub"]=="up":
        G.views=VR; K=len(VR)-1; wp=np.array(C["wp"]); best=np.zeros(K)
        def score(D):
            D=np.asarray(D); P=G.look(obs,np.c_[1+D.sum(1),-D]); X=path(obs,P)
            return np.linalg.norm((X[:,[9,14]]-wp)*np.array([.7,1,1]),axis=-1).mean(1)+0.05*np.clip(P[:,:10,6].mean(1)+0.7,0,None)+0.002*np.abs(D).sum(1)
        Jb=J0=score([best])[0]
        for r in range(3):
            D=[best+s_*np.eye(K)[k] for k in range(K) for s_ in STEPS+[-3,3]]; D=[x for x in D if np.abs(x).max()<=4]
            J=score(D); i=int(J.argmin())
            if J[i]>=Jb-1e-4: break
            Jb,best=J[i],D[i]
        ctx.log("up",[best.tolist(),np.round(h*100,1).tolist(),round(float(J0)*100,1),round(float(Jb)*100,1)]); best=best*C["sgn"]; return np.r_[1+best.sum(),-best]
    p=C["pull"]
    if C["aim"] and M["sub"]=="a" and t==21:
        G.views=VR[:5]; K=4; base=np.array([p,0,0,0.]); tg=np.array(C["tg"])
        def score(D):
            D=np.asarray(D); X=path(obs,G.look(obs,np.c_[1+D.sum(1),-D]))[:,9]
            return np.linalg.norm((X-tg)*np.array([.5,1,.7]),axis=1)+C["aiml"]*np.abs(D-base).sum(1),X
        J,X=score([base]); best,Jb,J0,X0=base,J[0],J[0],X[0]; Xb=X0
        for r in range(3):
            D=[best+s_*np.eye(K)[k] for k in range(K) for s_ in (-1,-.5,-.25,.25,.5,1)]; J,X=score(D); i=int(J.argmin())
            if J[i]>=Jb-1e-4: break
            Jb,best,Xb=J[i],D[i],X[i]
        ctx.log("aim",[best.tolist(),np.round(X0*100,1).tolist(),np.round(Xb*100,1).tolist()]); return np.r_[1+best.sum(),-best]
    return np.array([1+p,-p,0])

def high(obs,M):
    """Latched on the measured height; released if the hand sinks again before it is near the drop point."""
    h=obs["robot0_eef_pos"]; far=np.linalg.norm(h[:2]-np.array(C["drop"])[:2])>C["rad"]+0.02
    if h[2]>C["zhi"]: M["high"]=True
    elif far and h[2]<C["zhi"]-0.02: M["high"]=False
    return M.get("high",False)
def clear(t,obs,ctx):
    """Carry with the plain contrast; if that plan crosses the drawer front too low (it would push the drawer shut), pick weights that rise first."""
    M,G=ctx.memory,ctx.memory["G"]; G.views=V3; K=len(V3)-1; base=np.zeros(K); base[0]=C["s3w"]; g=np.array(C["drop"])
    def score(D):
        D=np.asarray(D); P=G.look(obs,np.c_[1+D.sum(1),-D]); X=path(obs,P)[:,:15]
        low=(np.clip(C["rim"]-X[...,2],0,None)*(X[...,1]<0.075)).max(1)
        adv=C["advs"]*(obs["robot0_eef_pos"][1]-X[...,1]); low=low+C["adv"]*(np.clip(C["rim"]-X[...,2],0,None)*np.clip(adv,0,None)).max(1)
        return low+0.15*np.linalg.norm(X[:,-1,:2]-g[:2],axis=-1)+0.03*np.clip(0.5-P[:,:10,6].mean(1),0,None)+C["lam"]*0.1*np.abs(D-base).sum(1),low
    best=base; J,L=score([best]); Jb=J[0]; L0=L[0]
    if L0>0 and C["clear"]:
        for r in range(C["rounds"]):
            D=[best+s_*np.eye(K)[k] for k in range(K) for s_ in STEPS]; D=[x for x in D if np.abs(x).max()<=4]
            J,L=score(D); i=int(J.argmin())
            if J[i]>=Jb-1e-4: break
            Jb,best,Lb=J[i],D[i],L[i]
        ctx.log("clear",[best.tolist(),np.round(obs["robot0_eef_pos"]*100,1).tolist(),round(float(L0)*100,1)]); best=base+(best-base)*C["sgn"]
    G.W=np.r_[1+best.sum(),-best]
def place(t,obs,ctx):
    """Over the drawer: look-ahead towards the trained release pose; inside 3 cm prefer the plan that lets go."""
    M,G=ctx.memory,ctx.memory["G"]; G.views=V3; h=obs["robot0_eef_pos"]; g=np.array(C["drop"]); K=len(V3)-1; base=np.zeros(K); base[0]=C["s3w"]
    def score(D):
        D=np.asarray(D); P=G.look(obs,np.c_[1+D.sum(1),-D]); X=path(obs,P); d=np.linalg.norm(X[...,:2]-g[:2],axis=-1)
        J=d[:,5:25].mean(1)+np.clip(g[2]-X[:,:15,2],0,None).mean(1)+C["sink"]*(np.clip(C["zhi"]-X[:,:12,2],0,None)*(d[:,:12]>C["rad"]+0.01)).max(1)
        if np.linalg.norm(h[:2]-g[:2])<C["rad"]: J=J+0.02*P[:,:10,6].mean(1)
        return J+C["lam"]*0.1*np.abs(D-base).sum(1),X
    best=base; J,X=score([best]); Jb=J0=J[0]
    for r in range(C["rounds"]):
        D=[best+s_*np.eye(K)[k] for k in range(K) for s_ in STEPS]; D=[x for x in D if np.abs(x).max()<=4]
        J,X=score(D); i=int(J.argmin())
        if J[i]>=Jb-1e-4: break
        Jb,best,Xb=J[i],D[i],X[i]
    best=base+(best-base)*C["sgn"]; G.W=np.r_[1+best.sum(),-best]; ctx.log("place",[best.tolist(),np.round(h*100,1).tolist(),round(float(J0)*100,1),round(float(Jb)*100,1)])
def _program(t,obs,internals,ctx):
    M=ctx.memory; G=M["G"]; G.seed=t
    if M["box"] is None: M["box"]=B.agent_xy(obs["agentview_image"])
    if M["stage"]==1: G.W=stage1(t,obs,ctx)
    elif M["stage"]==3 and C["place"] and high(obs,M) and obs["robot0_eef_pos"][1]<0.05: place(t,obs,ctx)
    elif M["stage"]==3: clear(t,obs,ctx)
    else:
        x,ok=B.wrist_xy(obs); z=obs["robot0_eef_pos"][2]
        if C["wr"] and ok and z<1.08 and action_open(obs): M["wr"]=(M["wr"]+[x-[0.008,0]])[-3:]
        box=np.median(M["wr"],0) if M["wr"] else M["box"]
        g=box+np.array(C["off"])
        G.views=V2; h=obs["robot0_eef_pos"]; K=len(V2)-1; best=np.zeros(K); X0=None; Jb=None; n=0
        def score(D):
            D=np.asarray(D); X=path(obs,G.look(obs,np.c_[1+D.sum(1),-D]))
            w=np.exp(-(X[...,2]-0.91)/C["tau"]); err=((X[...,:2]-g)**2).sum(-1); J=np.sqrt((w*err).sum(1)/w.sum(1))
            d=g-h[:2]; u=np.clip(((X[:,9,:2]-h[:2])@d)/(d@d+1e-6),0,1); off=np.linalg.norm(X[:,9,:2]-(h[:2]+u[:,None]*d),axis=1)
            return J+C["near"]*off+C["low"]*np.clip(X[...,2].min(1)-0.92,0,None)+C["lam"]*0.1*np.abs(D).sum(1),X
        J,X=score([best]); Jb=J0=J[0]; Xb=X[0]
        for r in range(C["rounds"]):
            D=[best+s_*np.eye(K)[k-1] for k in AX for s_ in STEPS]; D=[x for x in D if np.abs(x).max()<=4]
            J,X=score(D); i=int(J.argmin())
            if J[i]>=Jb-1e-4: break
            Jb,best,Xb=J[i],D[i],X[i]
        best=best*C["sgn"]; G.W=np.r_[1+best.sum(),-best]; lo=int(Xb[:,2].argmin())
        ctx.log("pick",[best.tolist(),np.round(g*100,1).tolist(),np.round(Xb[9]*100,1).tolist(),np.round(Xb[lo]*100,1).tolist(),lo,round(J0*100,1),round(Jb*100,1)])
    return []
def action_open(obs): return obs["robot0_gripper_qpos"][0]>0.03

def program(t,obs,internals,ctx):
    """Controls act on the final weights: 'flip' = opposite sign, 'roll' = same sizes on the wrong views, 'zero' = no contrast (word hiding and stage switch only)."""
    _program(t,obs,internals,ctx); G=ctx.memory["G"]; D=G.W.copy(); D[0]-=1.0; c=C.get("ctl") if ctx.memory["stage"]>=C.get("from",1) else None
    if c=="flip": D=-D
    elif c=="roll": D[1:]=np.roll(D[1:],1)
    elif c=="zero": D=D*0
    G.W=D; G.W[0]+=1.0
    if C.get("nostage") and ctx.memory["stage"]>1: ctx.memory["stage"]=1; G.views=V1; G.W=np.array([1+C["pull"],-C["pull"],0])
    return []
