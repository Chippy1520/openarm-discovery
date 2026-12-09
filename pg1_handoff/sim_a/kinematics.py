"""PG1 World._ik residual on a seven-hinge scratch chain; no simulated world."""
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

class Robot:
    def __init__(self,robot_only_xml):
        self.m = mj.MjModel.from_xml_path(str(Path(robot_only_xml)))
        assert (self.m.nq,self.m.nsite,self.m.ngeom,self.m.nu,self.m.ncam)==(7,1,0,0,0)
        self.s = mj.MjData(self.m)
        self.lo,self.hi = self.m.jnt_range.T
        self.fk(np.zeros(7)); self.inv = Rotation.from_matrix(self.s.site_xmat[0].reshape(3,3)).inv()

    def fk(self,q):
        self.s.qpos[:]=q; mj.mj_kinematics(self.m,self.s)
        return self.s.site_xpos[0].copy()

    def ik(self,p,seed):
        def residual(q):
            err = self.fk(q)-p
            rot = Rotation.from_matrix(self.s.site_xmat[0].reshape(3,3))
            return np.r_[err,.09*(rot*self.inv).as_rotvec(),.0004*(q-seed)]
        return least_squares(residual,np.clip(seed,self.lo,self.hi),bounds=(self.lo,self.hi),max_nfev=200).x
