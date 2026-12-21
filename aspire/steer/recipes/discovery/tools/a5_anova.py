import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=220)
from scipy.fft import dct
G=np.array([.0108,.0128,.0112])
d=np.load('outputs/grid_act.npz'); act=d['act']; P0=d['P0']
def grasp(a,p0):
    P=p0+np.cumsum(np.clip(a[...,:3],-1,1)*G,-2); c=a[...,6]>0; c=np.where(c.any(-1),c.argmax(-1),49)
    return np.take_along_axis(P,c[...,None,None],-2)[...,0,:],c
g,c=grasp(act,P0[:,:,None,None,:]); 
print('planned grasp xy cm (ep0) rows=scene cols=instr 0..9,IT'); 
for ax in (0,1): print(100*g[0,...,ax])
print('close step'); print(c[0])
def anova(Y):  # Y (10,10,F)
    m=Y.mean((0,1)); S=Y.mean(1)-m; L=Y.mean(0)-m; R=Y-m-S[:,None]-L[None]
    t=((Y-m)**2).sum(); return 10*(S**2).sum()/t,10*(L**2).sum()/t,(R**2).sum()/t
rng=np.random.default_rng(0)
Y=g[:,:,:10,:2].mean(0); print('grasp anova scene/instr/inter',anova(Y))
def null(Y,n=20):
    F=Y.reshape(100,-1); return np.mean([anova(F[rng.permutation(100)].reshape(Y.shape)) for _ in range(n)],0)
print('null',null(Y))
H=np.load('outputs/grid_h.npy',mmap_mode='r'); LY=[1,3,5,7,9,11,13,15]; ST=[0,4,7,9]
print('ANOVA per layer/step (mean of 2 eps): scene instr inter | cos(S_k,L_k) matched, mismatched')
for li in range(8):
    for si in (0,1,3):
        h=np.asarray(H[:,:,:,li,si],dtype=np.float32).mean(0)  # 10,11,50,720
        D=dct(h,axis=2,norm='ortho'); y=D[:,:10].reshape(10,10,-1)
        m=y.mean((0,1)); S=y.mean(1)-m; L=y.mean(0)-m
        nS=S/np.linalg.norm(S,axis=1,keepdims=True); nL=L/np.linalg.norm(L,axis=1,keepdims=True); cc=nS@nL.T
        # energy per dct mode band
        e=[anova(D[:,:10,a:b].reshape(10,10,-1)) for a,b in ((0,1),(1,3),(3,8),(8,50))]
        en=[((D[:,:10,a:b]-D[:,:10,a:b].mean((0,1)))**2).sum() for a,b in ((0,1),(1,3),(3,8),(8,50))]; en=np.array(en)/sum(en)
        print(LY[li],ST[si],'tot',np.array(anova(y)),'| cos',np.diag(cc).mean().round(2),((cc.sum()-np.trace(cc))/90).round(2),'argmax hits',(cc.argmax(0)==np.arange(10)).sum(),'| band energy',en,'inter/band',np.array([x[2] for x in e]))
