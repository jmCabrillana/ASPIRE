"""Slot bridge for the pick + activation servo for the place. Env switches for ablations.
REACH: word read in the destination slot before the lift ('' = off). CARRY: none|bowl. SERVO: 1|0. CANCEL: 1 = subtract the VLA's own plan.
ROTK: 1 keep the grasp orientation. SIGN: -1 = wrong direction (control). GATE: hold|always."""
import os, numpy as np, torch
from scipy.spatial.transform import Rotation as Ro
from steerlib import servo
from steerlib.kvroute import Router
DESCRIPTION="slot bridge + activation servo"
N_ACTION_STEPS=10
G=lambda k,d: os.environ.get(k,d)
REACH=G('REACH','rack'); CARRY=G('CARRY','bowl'); SERVO=int(G('SERVO','1')); ROTK=int(G('ROTK','1')); SIGN=float(G('SIGN','1')); RELEASE=int(G('RELEASE','1'))
ODD=list(range(1,16,2))
def setup(ctx):
    m=ctx.vla.model.vlm_with_expert; tok=m.processor.tokenizer; st=ctx.memory
    R=Router(m); ctx.patch(m,'forward',R.forward); st['R']=R
    emb=m.get_vlm_model().text_model.get_input_embeddings()
    def E(w):
        i=tok(' '+w)['input_ids']; assert len(i)==1
        return emb(torch.tensor([i],device='cuda'))[0,0].detach()*960**.5
    T=[tok.decode([i]).strip() for i in tok(ctx.instruction+'\n')['input_ids']]
    d=max(i for i,w in enumerate(T) if w and w not in('the','a')); b=T.index('bottle')
    st['reach']={'swap':{d:E(REACH)},'layers':ODD} if REACH else None
    st['carry']={'none':None,'bowl':{'hide':[b-1],'swap':{b:E('bowl')},'layers':ODD}}[CARRY]
    st['S']=servo.Servo(ctx,rot=bool(ROTK))
    st.update(closed=0,g=None,phase='reach',way=[])
def program(t,obs,internals,ctx):
    st=ctx.memory; S=st['S']; S.seed=t; eef=np.asarray(obs['robot0_eef_pos']); w=float(obs['robot0_gripper_qpos'][0]-obs['robot0_gripper_qpos'][1])
    if 'plate' not in st:
        st['plate']=servo.plate_xy(obs['agentview_image']); ctx.log('plate',np.round(st['plate'],3).tolist())
    S.vec=None; v=0.0 if 'last' not in st else np.linalg.norm(eef-st['last']); st['last']=eef.copy()
    if st['phase']=='reach': st['way'].append((eef.copy(),Ro.from_quat(obs['robot0_eef_quat'])))
    if st['phase'] in('lift','carry','down') and w<0.004:                          # empty hand: back to the own pre-grasp pose, try again
        st['phase']='back'; st['n']=0; ctx.log('empty',t)
    st['R'].spec=st['carry'] if st['phase'] in('lift','carry','down') else st['reach']
    if st['phase']=='reach' or not SERVO: return []
    if st['phase']=='back':
        p,Rp=st['pre']; e=p-eef; st['n']+=1
        if np.linalg.norm(e)<0.03 or st['n']>6: st['phase']='reach'; st['way']=[]; st['closed']=0; return []
        step=e*0.8; step*=min(1,0.07/max(np.linalg.norm(step),1e-6)); S.command(obs,step,Rp,grip=-1.0); return []
    e=st['plate']-eef[:2]; d=np.linalg.norm(e); zg=st['g'][2]; ph=st['phase']
    if ph=='lift' and eef[2]>zg+0.09: ph='carry'
    if ph=='carry' and d<0.02 and v<0.03: ph='down'
    if ph=='down' and d>0.05 and eef[2]>zg+0.03: ph='carry'
    st['phase']=ph
    zt={'lift':zg+0.16,'carry':zg+0.14,'down':zg-0.01}[ph]
    step=e*(0.15 if ph=='lift' else 0.7); step=step*min(1,0.07/max(np.linalg.norm(step),1e-6))
    dz=np.clip(0.8*(zt-eef[2]),-0.03,0.07)
    st['low']=st.get('low',0)+1 if ph=='down' and eef[2]<zg+0.03 else 0
    grip=-1.0 if RELEASE and st['low']>=4 and d<0.03 else None
    w_,nat,got=S.command(obs,np.r_[step,dz],st['Rg'],grip=grip,sign=SIGN)
    r=lambda x:' '.join('%.1f'%v for v in np.r_[x[:3]*100,x[3:]])
    ctx.log('servo',f"{t} {ph} err{np.round(e*100,1).tolist()} z{(eef[2]-zg)*100:.1f} w{w*100:.1f} want{r(w_)} nat{r(nat)} got{r(got)}")
    return []
def on_step(t,obs,action,ctx):
    st=ctx.memory; q=float(obs['robot0_gripper_qpos'][0]-obs['robot0_gripper_qpos'][1]); eef=np.asarray(obs['robot0_eef_pos']); z=float(eef[2])
    if st['phase']=='reach':
        if action[6]>0 and q<0.07:
            st['closed']+=1
            if st['closed']==6: st['g']=eef.copy(); st['Rg']=Ro.from_quat(obs['robot0_eef_quat']); st['pre']=st['way'][max(0,len(st['way'])-4)] if st['way'] else st.get('pre',(eef.copy()+[0,0,.08],st['Rg']))
            if st['closed']>=8 and z>st['g'][2]+0.02: st['phase']='lift'; ctx.log('hold',f"{t} {np.round(eef,3).tolist()} w{q*100:.1f}")
        elif action[6]<0: st['closed']=0
    elif st['phase'] in('lift','carry','down') and action[6]<0 and q>0.07:
        ctx.log('open',f"{t} {np.round(eef,3).tolist()}"); st['phase']='reach'; st['closed']=0; st['way']=[]
