from votemix_core import *
C=Core(); M=dctm(3).cuda(); d=np.load('outputs/grid_act.npz'); ins=[str(x) for x in d['ins'][:10]]
NC=7; mu=np.zeros((NC,8,10,4,3,960),np.float32); cnt=np.zeros(NC); c=[0]
SM=np.zeros((NC,10,8,10,4,3,960),np.float16); s_=[0]
def rec(l,n,P):
    x=torch.einsum('km,sbmd->bskd',M,P).mean(0).cpu().numpy(); mu[c[0],l//2,n]+=x; SM[c[0],s_[0],l//2,n]+=(x/2).astype(np.float16)
S=Seg(C.v,rec=rec).install()
for ch in range(NC):
    c[0]=ch
    for s in range(10):
        s_[0]=s
        for e in (0,1):
            C.run([(ob(ep('libero_spatial',s,e),ch),i) for i in ins],bs=10); cnt[ch]+=1
    mu[ch]/=cnt[ch]
np.save('outputs/mu_phase.npy',mu); np.save('outputs/scene_mean.npy',SM); print('ok',cnt, np.abs(mu[0]-np.load('outputs/seg_mu.npy')).max())
