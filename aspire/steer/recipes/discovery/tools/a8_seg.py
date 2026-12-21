from votemix_core import *
C=Core(); M=dctm(3).cuda()
d=np.load('outputs/grid_act.npz'); ins=[str(x) for x in d['ins']]
R=np.lib.format.open_memmap('outputs/seg.npy',mode='w+',dtype=np.float16,shape=(2,10,11,8,10,4,3,960))
cur=[0,0]
def rec(l,n,P): R[cur[0],cur[1],:,l//2,n]=torch.einsum('km,sbmd->bskd',M,P).cpu().numpy()
S=Seg(C.v,rec=rec).install()
for e in (0,1):
    for s in range(10):
        cur[:]=[e,s]; o=ob(ep('libero_spatial',s,e),0); a=C.run([(o,i) for i in ins])
        if s==0: print('max dev from unpatched',np.abs(a-d['act'][e,s]).max(),flush=True)
