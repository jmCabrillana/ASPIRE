"""Where is the small blue box (cream cheese)? Colour blob in the wrist view -> table (x, y), pinhole model of wristloc."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from steerlib import scene, wristloc as W
def blob(v, lim=212, minpx=60):
    """Largest blue blob in an UPRIGHT wrist image: (u, v, pixels, touches the edge) or None."""
    v=v.astype(int); m=(v[...,2]-v[...,0]>22)&(v[...,2]>60); m[lim:]=0
    m=ndimage.binary_closing(m,iterations=2); l,n=ndimage.label(m)
    if not n: return None
    s=ndimage.sum(m,l,range(1,n+1)); k=int(np.argmax(s))
    if s[k]<minpx: return None
    ys,xs=np.nonzero(l==k+1); u0,u1,v0,v1=xs.min(),xs.max(),ys.min(),ys.max()
    return (u0+u1)/2,(v0+v1)/2,int(s[k]),bool(u0<=1 or u1>=254 or v0<=1 or v1>=lim-2)
def wrist_xy(obs):
    """(xy, reliable) from the wrist camera, or (None, False)."""
    b=blob(obs["robot0_eye_in_hand_image"][::-1,::-1])
    if b is None: return None,False
    h=np.asarray(obs["robot0_eef_pos"],float); s=(h[2]-0.905+W.CAMZ)/W.F
    q,l=-(b[1]-W.CY)*s+W.CAMX,(b[0]-W.CX)*s; a=W.yaw(obs["robot0_eef_quat"]); C,S=np.cos(a),np.sin(a)
    return h[:2]+np.array([C*q-S*l,S*q+C*l]),not b[3]
def agent_xy(img):
    """(x, y) from the RAW agentview frame at t=0."""
    v=img[::-1,::-1].astype(int); m=(v[...,2]-v[...,0]>25)&(v[...,2]>70); m[:130]=0; m[200:]=0
    l=scene.largest(m,40)
    if l is None: return None
    ys,xs=np.nonzero(l); return scene.backproject((255-xs.mean(),255-ys.mean()),0.91)[:2]
