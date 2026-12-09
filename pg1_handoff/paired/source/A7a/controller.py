"""Sensor-only action generator. Independent of simulator, scorer, expert and I/O.
Only the private simulator harness may issue these experimental proposals.
"""
import numpy as np
from kinematics import Robot
from vision import HALF

OPEN,CLOSE=.069,.024
PHASES=('survey','pregrasp','descend','close','lift','carry','lower','open','withdraw')
DURATION=(10,30,28,26,44,50,44,20,38)
DZ=lambda d: np.array([0.,0.,d])

class Controller:
    def __init__(self):
        self.robot=Robot(); self.i=0; self.k=0; self.tick=0; self.stop=None
        self.cmd=None; self.goal=None; self.cube=self.floor=None; self.tracks=[]; self.events=[]

    def wants_frame(self):
        # Slower camera clock, and a fresh exposure at each transition.
        return self.tick%10==0 or self.k in (0,DURATION[self.i]-1)

    def step(self,q,frame):
        """q is the current measured 7 joints + full jaw gap; frame is optional."""
        if self.stop: raise RuntimeError(self.stop)
        q=np.asarray(q,float); assert q.shape==(8,) and np.isfinite(q).all()
        tcp=self.robot.fk(q[:7]); phase=PHASES[self.i]
        if frame is not None:
            assert frame.t==self.tick
            if frame.floor is not None:
                self.current_floor=frame.floor.copy(); self.floor_tick=self.tick
            if phase=='survey' and frame.center is not None and frame.floor is not None:
                self.tracks.append((frame.center.copy(),frame.floor.copy()))
        if self.cmd is None: self.cmd=np.r_[q[:7],OPEN]
        if self.k==0:
            self.start=self.cmd.copy(); arm=self.start[:7]; g=OPEN; p=None; seed=arm
            if phase=='pregrasp':
                self.cube,self.floor=np.median(np.array(self.tracks),axis=0)
                p=self.cube+DZ(.197); seed=np.array([.3,.3,0,1.4,0,.1,0])
            if phase=='descend': p=self.cube+DZ(.008)
            if phase=='close': g=CLOSE
            if phase=='lift':
                self.grasp_offset=tcp-self.cube; p=self.cube+DZ(.197); g=CLOSE
            if phase=='carry':
                # Prefer the measured center. If its nominal seat misses by more
                # than one cube half-width, try interior points toward the arm.
                self.seat=self.floor.copy(); z=self.cube[2]+.197
                for dx in (0.,-HALF,-1.5*HALF):
                    pt=self.floor+np.array([dx,0.,0.]); hover=self.robot.ik(np.r_[pt[:2],z],arm)
                    dest=pt+DZ(.024); err=self.robot.fk(self.robot.ik(dest,hover))-dest
                    if dx==0 or np.linalg.norm(err)<best:
                        self.seat=pt; best=np.linalg.norm(err)
                    if best<HALF: break
                p=np.r_[self.seat[:2],z]; g=CLOSE
            if phase=='lower': p=self.seat+DZ(.024); g=CLOSE
            if phase=='withdraw': p=np.r_[self.seat[:2],self.cube[2]+.197]
            if p is not None: arm=self.robot.ik(p,seed)
            self.goal=np.r_[arm,g]; self.target_tcp=p
            self.events.append(dict(tick=self.tick,phase=phase,tcp=tcp.tolist(),jaw=float(q[7]),goal=None if p is None else p.tolist(),ik_residual=None if p is None else float(np.linalg.norm(self.robot.fk(arm)-p))))
        # Spread closure over the existing stationary window; no change to lift time.
        ramp=1.0 if phase=='close' else .72
        u=min(1.,(self.k+1)/(ramp*DURATION[self.i])); self.cmd=self.start+(self.goal-self.start)*(u*u*(3-2*u))
        self.k+=1; self.tick+=1
        if self.k==DURATION[self.i]:
            if phase=='survey' and len(self.tracks)<2: self.stop='insufficient fresh survey'
            if phase=='close' and not .029<q[7]<.045: self.stop='no measured grasp-width witness'
            if phase in ('lift','carry','lower') and not .028<q[7]<.046: self.stop='lost measured grip-width witness'
            if phase=='lift' and tcp[2]-self.cube[2]<.16: self.stop='insufficient measured tool lift'
            if phase=='lower':
                # Kinematic support proxy for this simulated fixture, NOT a force witness.
                bottom=tcp-self.grasp_offset-DZ(HALF); delta=bottom-self.floor
                fresh=self.tick-1-getattr(self,'floor_tick',-1000)<=10
                agree=fresh and np.linalg.norm(self.current_floor-self.floor)<.012
                self.events.append(dict(tick=self.tick-1,phase='support_proxy',bottom_minus_floor=delta.tolist(),fresh=bool(fresh),carton_agrees=bool(agree),jaw=float(q[7])))
                if not (agree and abs(delta[0])<.043 and abs(delta[1])<.031 and -.012<delta[2]<.008): self.stop='insufficient geometric seating evidence'
            if phase=='withdraw': self.stop='completed'
            if not self.stop: self.i+=1; self.k=0
        return self.cmd.copy()
