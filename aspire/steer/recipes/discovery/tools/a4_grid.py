from votemix_core import *
import json
C=Core()
from libero import benchmark
import io,contextlib
ins=[]
for t in range(10): ins.append(str(ep('libero_spatial',t,0)['instruction']))
ins.append(IT)
LY=[1,3,5,7,9,11,13,15]; ST=[0,4,7,9]
eps=(0,1)
A=np.lib.format.open_memmap('outputs/grid_h.npy',mode='w+',dtype=np.float16,shape=(len(eps),10,11,len(LY),len(ST),50,720))
act=np.zeros((len(eps),10,11,50,7),np.float32); P0=np.zeros((len(eps),10,3))
cap={}
def hk(l):
    def h(m,i,o):
        cap.setdefault(l,[]).append(o)   # mlp output
    return h
def pre(l):
    def h(m,i): cap.setdefault(('r',l),[]).append(i[0])
    return h
# residual leaving layer l = input of post_attention_layernorm of l + mlp out
hs=[]
for l in LY:
    hs+= [C.xl[l].mlp.register_forward_hook(hk(l)), C.xl[l].post_attention_layernorm.register_forward_pre_hook(pre(l))]
for a,k in enumerate(eps):
    for s in range(10):
        o=ob(ep('libero_spatial',s,k),0); P0[a,s]=o['robot0_eef_pos']; cap.clear()
        act[a,s]=C.run([(o,i) for i in ins])
        for li,l in enumerate(LY):
            for si,st in enumerate(ST):
                A[a,s,:,li,si]=(cap[l][st]+cap[('r',l)][st]).float().cpu().numpy()
    print(k,flush=True)
np.savez('outputs/grid_act.npz',act=act,P0=P0,ins=ins)
