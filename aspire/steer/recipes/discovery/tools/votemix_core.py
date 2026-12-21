"""Batched offline runner: planned chunks + captured expert activations with a fixed noise seed. CPU/GPU light."""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'library')
import numpy as np, torch
from steer.rollout import Policy
G=np.array([.0108,.0128,.0112])   # executed metres per unit command (fit on trained runs, r .95-.98)
I1="pick up the black bowl next to the ramekin and place it on the plate"
I8="pick up the black bowl next to the plate and place it on the plate"
IT="Pick the akita black bowl next to the ramekin and place it on the plate"
KEYS=("agentview_image","robot0_eye_in_hand_image","robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos")
def ep(suite,t,k,root='outputs/rec/n10'):
    d=np.load(f'{root}/{suite}__{t}__{k}.npz'); return {x:d[x] for x in d.files}
def ob(d,i): return {k:d[k][i] for k in KEYS}
class Core:
    def __init__(s):
        s.p=Policy(); s.pol=s.p.policy; s.m=s.pol.model; s.v=s.m.vlm_with_expert
        for q in s.pol.parameters(): q.requires_grad_(False)
        s.vl=s.v.get_vlm_model().text_model.layers; s.xl=s.v.lm_expert.layers
        z=torch.zeros(1,7,device='cuda'); s.mean=s.p.post(z).squeeze(0).float().cuda(); s.std=s.p.post(z+1).squeeze(0).float().cuda()-s.mean
    def batch(s,items):
        bs=[s.p.batch(o,i) for o,i in items]
        b={k:torch.cat([x[k] for x in bs]) for k in bs[0] if k!='task'}; b['task']=[x['task'][0] for x in bs]
        return s.pol._prepare_batch(s.p.pre(b))
    def noise(s,n,seed=0):
        g=torch.Generator().manual_seed(seed); return torch.randn(1,50,s.m.config.max_action_dim,generator=g).expand(n,-1,-1).cuda()
    def run(s,items,seed=0,bs=16,grad=False):
        out=[]
        for i in range(0,len(items),bs):
            it=items[i:i+bs]; b=s.batch(it)
            with torch.set_grad_enabled(grad):
                a=s.pol._get_action_chunk(b,s.noise(len(it),seed))*s.std+s.mean
            out.append(a if grad else a.float().cpu().numpy())
        return out[0] if grad else np.concatenate(out)
def path(a,p0): return np.asarray(p0)[...,None,:]+np.cumsum(np.clip(a[...,:3],-1,1)*G,-2)
def close(a):
    c=a[...,6]>0; return np.where(c.any(-1),c.argmax(-1),49)
def grasp(a,p0):
    P=path(a,p0); c=close(a); return P[np.arange(len(a)),c]
class KV:
    """Interchange of prefix key/values between items of one batch. plan=[(layers, segment, src_index_tensor)] or None.
    fn(l, K, V, seg, step) optional edit. Segments: image,image2,lang,state."""
    SEG={'image':slice(0,64),'image2':slice(64,128),'lang':slice(128,-1),'state':slice(-1,None)}
    def __init__(s,core):
        s.v=core.v; s.o=core.v.forward; s.plan=None; s.v.forward=s.f
    def f(s,attention_mask=None,position_ids=None,past_key_values=None,inputs_embeds=None,use_cache=None):
        pre=past_key_values is None
        if not pre and s.plan:
            attention_mask=attention_mask.clone()
            for L,seg,src in s.plan:
                if seg=='lang': 
                    n=past_key_values.layers[1].keys.shape[2]; am=attention_mask
                    attention_mask[:,:,128:n-1]=am[src][:,:,128:n-1].clone()
        r=s.o(attention_mask=attention_mask,position_ids=position_ids,past_key_values=past_key_values,inputs_embeds=inputs_embeds,use_cache=use_cache)
        if pre and s.plan:
            kv=r[1]
            orig={l:(kv.layers[l].keys.clone(),kv.layers[l].values.clone()) for l in range(16)}
            for L,seg,src in s.plan:
                sl=s.SEG[seg]
                for l in L:
                    kv.layers[l].keys[:,:,sl]=orig[l][0][src][:,:,sl]; kv.layers[l].values[:,:,sl]=orig[l][1][src][:,:,sl]
        return r
from types import SimpleNamespace
def dctm(K=3,n=50): return torch.tensor([[np.sqrt((1 if k==0 else 2)/n)*np.cos(np.pi*(i+.5)*k/n) for i in range(n)] for k in range(K)],dtype=torch.float32)
class Seg:
    """Splits the cross-attention output of the action expert by source segment (exact, linear) and lets edit(l,step,parts)->delta act.
    parts: (4,B,50,960) for image, image2, lang, state. layer order: odd layers in call order."""
    def __init__(s,v,edit=None,rec=None):
        s.v,s.edit,s.rec=v,edit,rec; s.n=0; s.o=v.eager_attention_forward; s.fo=v.forward
    def forward(s,**k):
        if k.get('past_key_values') is None: s.n=0; s.pre=True
        else: s.pre=False; s.c=0
        r=s.fo(**k)
        if not s.pre: s.n+=1
        return r
    def attn(s,attention_mask,B,hd,q,k,v):
        if s.pre or q.shape[1]!=50 : return s.o(attention_mask,B,hd,q,k,v)
        l=s.c; s.c+=1
        if l%2==0: return s.o(attention_mask,B,hd,q,k,v)
        g=q.shape[2]//k.shape[2]; kk=k.repeat_interleave(g,2).float(); vv=v.repeat_interleave(g,2)
        w=torch.einsum('bqhd,bkhd->bhqk',q.float(),kk)*hd**-.5
        w=w.masked_fill(~attention_mask[:,None],torch.finfo(torch.float32).min).softmax(-1)
        n=k.shape[1]; parts=[]
        for a,b in ((0,64),(64,128),(128,n-1),(n-1,n)):
            parts.append(torch.einsum('bhqk,bkhd->bqhd',w[...,a:b],vv[:,a:b].float()).reshape(B,50,-1))
        P=torch.stack(parts)
        if s.rec is not None: s.rec(l,s.n,P)
        out=P.sum(0)
        if s.edit is not None:
            d=s.edit(l,s.n,P)
            if d is not None: out=out+d
        return out.to(v.dtype)
    def install(s): s.v.forward=s.forward; s.v.eager_attention_forward=s.attn; return s
