"""Camera-only survey calibration and compact online RGB-D token. No simulator imports."""
import cv2
import numpy as np
cv2.setNumThreads(1)

def survey(rgb, depth, cue, K, T):
    if np.asarray(cue).shape!=(4,) or cue[-1]!=1: raise ValueError('missing valid Qwen target')
    h,w=depth.shape; assert (h,w)==(360,640)
    K=np.array(K)*4; K[2,2]=1; K[:2,2]+=1.5
    rot=np.array(T)[:3,:3] @ np.linalg.inv(K); origin=np.array(T)[:3,3]
    def cloud(mask):
        y,x=np.nonzero(mask&(depth>0));return origin+(np.column_stack([x,y,np.ones_like(x)])*depth[y,x,None]*.001)@rot.T
    r,g,b=rgb.astype('i4').transpose(2,0,1); u,v=(cue[:2]*[w,h]).astype(int)
    # No color override: take the component containing the Qwen-selected candidate, even on a wrong answer.
    # Use Qwen's chosen component color, not the request. Opposite-color cubes
    # can touch in projection; union-connected components then merge two physical objects.
    ch,other=(b,r) if b[v,u]>r[v,u] else (r,b)
    mask=(ch>48)&(ch>other*1.52)&(ch>g*1.32);_,cc=cv2.connectedComponents((mask&(depth>0)).astype('u1'),connectivity=8)
    if cc[v,u]==0: raise ValueError('cue outside measured foreground')
    p=cloud(cc==cc[v,u]); c=cloud((r>1.2*g)&(r<1.65*g)&(g>1.25*b));assert len(p)>20 and len(c)>500
    # Survey optical frame is static. Visible front and lateral faces provide stable plane coordinates;
    # no class-size offset or inferred CAD center required by the action regressor.
    def sides(a):
        lo,hi=np.quantile(a[:,2],[.02,.98]);return a[(a[:,2]>lo+.003)&(a[:,2]<hi-.003)]
    def plane(v,qt):
        edge=np.quantile(v,qt);sel=v[np.abs(v-edge)<.0013];return np.median(sel)
    s=sides(p); wall=sides(c); target=[plane(s[:,0],.03),plane(s[:,1],.97)]
    dest=[plane(wall[:,0],.97),plane(wall[:,1],.97)]
    return np.asarray([*target,*dest],dtype='f8')

def small(rgb,z):
    # Align the exact archived 160x90 full-frame input with the online full-frame sensor.
    a=cv2.resize(rgb,(32,18),interpolation=cv2.INTER_AREA);d=cv2.resize(z,(32,18),interpolation=cv2.INTER_NEAREST)
    return np.concatenate([a,np.uint8(np.clip(np.rint(d*.1),0,255))[...,None]],-1)
