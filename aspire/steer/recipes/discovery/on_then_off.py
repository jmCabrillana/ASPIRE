"""Strict undo test. Phase 1: the FROZEN VLA performs the trained action (instruction ON) for a fixed number of steps. Phase 2: a harness script (not the
program) opens the hand, lifts and drives the arm back to its start pose. Phase 3: the program (or the frozen VLA) under the task's own instruction, up to 300
steps, judged by the benchmark's goal check. A touch no longer satisfies the goal.  usage: on_then_off.py prog|none[,prog2..] episodes outdir [on_steps]"""
import sys,os; sys.path.insert(0,'.')
import numpy as np, torch
from scipy.spatial.transform import Rotation as Ro
import steer.rollout as RO
from steer.hooks import Steering
from steer.introspect import Introspect
from steer.library import Context, load_program
progs,eps,out=sys.argv[1].split(','),[int(x) for x in sys.argv[2].split(',')],sys.argv[3]; ON=int(sys.argv[4]) if len(sys.argv)>4 else 85; STEPS=int(os.environ.get('STEPS','300'))
pol=RO.Policy(); st=Steering(pol); intro=Introspect(pol); T=RO.load_task('libero_goal_task',7); env=RO.make_env(T); assert max(eps)<20
K=("agentview_image","robot0_eye_in_hand_image","robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos")
score={p:[] for p in progs}
for e in eps:
  for p in progs:
    name=p if p=='none' else os.path.basename(p)[:-3]; os.makedirs(f'{out}/{name}',exist_ok=True)
    env.seed(e); torch.manual_seed(e); env.reset(); obs=env.set_init_state(T.init_states[e%len(T.init_states)])
    for _ in range(10): obs,*_=env.step(RO.DUMMY_ACTION)
    for r in env.robots: r.controller.use_delta=True
    home=obs['robot0_eef_pos'].copy(); hq=Ro.from_quat(obs['robot0_eef_quat']); pol.reset(); F=[]
    snap=lambda t:F.append((t,*[np.array(obs[k]) for k in K]))
    for t in range(ON): obs,*_=env.step(pol.act(obs,'turn on the stove').tolist())
    snap(-2)
    for t in range(110):
        up=t<25; err=(home-obs['robot0_eef_pos']); rot=(hq*Ro.from_quat(obs['robot0_eef_quat']).inv()).as_rotvec()
        a=np.r_[np.clip(err*(0 if up else 10),-1,1),np.zeros(3) if up else np.clip(rot*3,-.5,.5),-1]; 
        if up: a[2]=0.6
        obs,*_=env.step(a.tolist())
    snap(-1); start_ok=bool(env.check_success()); mod=None if p=='none' else load_program(p); ctx=Context(T,pol,st,intro); pol.reset(); st.clear(); done=None; acts=[]; torch.manual_seed(e)
    try:
        if mod: mod.setup(ctx)
        for t in range(1,STEPS+1):
            ctx.t=t
            if pol.chunk_due():
                if t%10==1: snap(t)
                if mod: st.set(mod.program(t,{k:(v.copy() if hasattr(v,'copy') else v) for k,v in obs.items()},None,ctx) or [])
            a=pol.act(obs,T.instruction); acts.append(a); obs,*_=env.step(a.tolist())
            if env.check_success(): done=t; break
    finally: ctx.close(); st.clear()
    snap(STEPS+1); z=list(zip(*F)); score[p].append(done is not None and not start_ok)
    np.savez_compressed(f'{out}/{name}/episode_{e}.npz',success=done is not None,start_ok=start_ok,instruction=T.instruction,t=np.array(z[0]),actions=np.array(acts),logs=str(ctx.logs[-200:]),**{k:np.stack(v) for k,v in zip(K,z[1:])})
    print(f'ep {e} {name}: goal already true at start={start_ok}, undone at {done}; home err {np.linalg.norm(home-F[1][3])*100:.1f} cm',flush=True)
for p in progs: print(p,sum(score[p]),'/',len(score[p]))
