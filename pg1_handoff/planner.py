"""Path A: metric waypoint proposals only. No robot transport or ACT weights.
FK is caller-owned, takes 7 measured radians and returns jaw-center XYZ in
base metres. Proposals are not collision-checked trajectories or permission
for hardware motion. With no validated physical witness, never open to place.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Proposal:
    phase: str
    target_xyz: tuple | None
    jaw: str
    reason: str


class Planner:
    def __init__(self, fk=None):
        self.fk=fk
        self.reset()

    def reset(self):
        self.phase='approach'; self.request=None; self.last_t=-np.inf
        self.pick=None; self.close_t=None

    def propose(self, scene):
        if scene.t<=self.last_t: raise ValueError('reset planner between episodes')
        self.last_t=scene.t
        if self.request is None: self.request=scene.request
        if self.request!=scene.request:
            self.phase='abort'
        def hold(why): return Proposal('hold',None,'hold',why)
        if self.phase=='abort': return hold('request changed; reset required')
        obj=scene.target; c=scene.carton
        if obj is None or c is None or c.seen_at!=scene.t or obj.seen_at!=scene.t:
            return hold('missing fresh target or carton')
        xyz=np.array(obj.xyz); hover=xyz+[0,0,.09]
        tcp=None if self.fk is None else np.asarray(self.fk(np.asarray(scene.q[:7])),float)
        if tcp is not None and (tcp.shape!=(3,) or not np.isfinite(tcp).all()): return hold('invalid FK')
        def near(goal): return tcp is not None and np.linalg.norm(tcp-goal)<.012
        if self.phase=='approach':
            if not near(hover): return Proposal('approach',tuple(hover),'open','above fresh surface')
            self.phase='align'
        if self.phase=='align':
            if not near(xyz): return Proposal('align',tuple(xyz),'open','visible surface proxy')
            self.phase='close'; self.pick=xyz.copy(); self.close_t=scene.t
        if self.pick is None or self.close_t is None or tcp is None:
            return hold('no verified approach history or FK')
        if self.phase=='close':
            if scene.t-self.close_t<.8: return Proposal('close',tuple(self.pick),'close','timed acquisition proposal')
            self.phase='verify_lift'
        if self.phase=='verify_lift':
            lift=self.pick+[0,0,.075]
            if not near(lift): return Proposal('verify_lift',tuple(lift),'close','test lift only')
            if xyz[2]-self.pick[2]<.045 or np.linalg.norm(xyz-tcp)>.06:
                self.phase='abort'; return hold('no visual co-lift')
            self.phase='carry'
        if np.linalg.norm(xyz-tcp)>.08: return hold('payload not near gripper')
        x0,x1,y0,y1=c.floor_xy
        goal=((x0+x1)/2,(y0+y1)/2,c.rim_z+.10)
        if near(goal): return hold('over carton; underside and support loss unverified')
        # Separate vertical clearance and lateral transit; no swept-arm certificate.
        if tcp[2]<goal[2]-.012: goal=(tcp[0],tcp[1],goal[2])
        return Proposal('carry',tuple(goal),'close','visually associated payload; no release authority')
