"""Fixed calibrated RGB + millimetre optical-Z -> metric cube and carton tracks.
Unseen tracks return None rather than silently becoming layout coordinates.
"""
import cv2
import numpy as np
from dataclasses import dataclass

HALF = .018  # nominal 36 mm cube
@dataclass(frozen=True)
class Frame:
    t: int
    center: np.ndarray | None
    surface: np.ndarray | None
    floor: np.ndarray | None # rim midpoint x,y and measured floor top z
    rim_z: float | None

class Tracker:
    def __init__(self,color,K,T_base_camera):
        from ..world import WorldModel
        WorldModel(K,T_base_camera)  # reject invalid intrinsics or non-rigid calibration
        self.K=np.asarray(K,dtype=float).copy(); self.T=np.asarray(T_base_camera,dtype=float).copy()
        if not np.allclose(self.K[[0,1],[1,0]],0): raise ValueError('use rectified zero-skew intrinsics')
        if color not in ('red','blue'): raise ValueError(color)
        self.color=color; self.last=None; self.last_t=-100

    def update(self,rgb,z,t):
        h,w=z.shape
        assert (w,h)==(320,180) and rgb.shape==(h,w,3) and rgb.dtype==np.uint8 and z.dtype==np.uint16
        fx,fy=self.K[0,0],self.K[1,1]; cx,cy=self.K[:2,2]
        def points(mask):
            v,u=np.nonzero(mask & (z>0)); d=z[v,u]*.001
            return self.T[:3,3]+np.column_stack(((u-cx)*d/fx,(v-cy)*d/fy,d))@self.T[:3,:3].T
        r,g,b=rgb.astype(np.int32).transpose(2,0,1)
        ch,op=(r,b) if self.color=='red' else (b,r)
        mask=(ch>48)&(ch>1.52*op)&(ch>1.45*g)&(z>0)
        n,lab,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
        candidates=[]
        for i in range(1,n):
            if not 10<=stats[i,cv2.CC_STAT_AREA]<=800: continue
            p=points(lab==i); top=np.quantile(p[:,2],.85); face=p[np.abs(p[:,2]-top)<.0022]
            if len(face)<8: continue
            # Top face is horizontal. Its XY is less viewpoint-biased than all-surface median.
            lo,hi=np.quantile(face[:,:2],[.015,.985],axis=0); span=hi-lo
            if np.any(span<.018) or np.any(span>.052): continue
            c=np.r_[(lo+hi)/2,np.median(face[:,2])-HALF]; distance=0.
            if t-self.last_t<=16:
                distance=np.linalg.norm(c-self.last)
                if distance>.042+.011*(t-self.last_t): continue
            candidates.append((len(face),distance,c,np.median(p,axis=0)))
        center=surface=None
        if candidates:
            _,_,center,surface=max(candidates,key=lambda v:v[0]/(1+20*v[1])); self.last=center; self.last_t=t
        p=points((r>1.2*g)&(r<1.65*g)&(g>1.25*b)); floor=rim_z=None
        if len(p)>100:
            low,high=np.quantile(p[:,2],[.08,.98]); bottom=p[np.abs(p[:,2]-low)<.003]; rim=p[np.abs(p[:,2]-high)<.004]
            if .12<high-low<.18 and len(bottom)>40 and len(rim)>15:
                # The visible floor patch is truncated by the near wall: center the known full rim instead.
                lo,hi=np.quantile(rim[:,:2],[.012,.988],axis=0)
                # In this oblique camera the near X edge is often clipped. Require
                # a tall, wide face at the far X edge before offsetting it inward.
                wall=p[(p[:,2]>low+.025)&(p[:,2]<high-.012)&(np.abs(p[:,0]-hi[0])<.007)]
                if len(wall)>20 and np.ptp(wall[:,1])>.10 and .18<hi[1]-lo[1]<.23:
                    floor=np.array([np.median(wall[:,0])-.146,(lo[1]+hi[1])/2,np.median(bottom[:,2])]); rim_z=float(high)
        return Frame(t,center,surface,floor,rim_z)
