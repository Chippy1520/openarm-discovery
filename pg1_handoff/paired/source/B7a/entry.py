"""Sensor-only per-tick interface for a parent's independent SIMULATION harness.
No seed, cache, simulator callback, scorer, expert, GT or hardware transport here.
Supply a verified Qwen reset cue; on rejection, no proposal is available. Do not
replace rejection with a pixel selector or execute this model on hardware.
"""
from pathlib import Path
import numpy as np
from policy import Stream, EXEC

class Candidate:
    def __init__(self,checkpoint=None):
        self.s=Stream(Path(checkpoint or Path(__file__).with_name('path-b.pt')));self.ok=False
    def reset(self, survey_rgb, survey_depth_mm, qwen_uvzm, request):
        self.ok=False;self.t=0;self.chunk=None
        if request not in ('red','blue'):return False
        cue=np.asarray(qwen_uvzm,dtype='f4')
        if cue.shape!=(4,) or not np.isfinite(cue).all() or cue[3]!=1 or cue[2]<=0 or np.any(cue[:2]<0) or np.any(cue[:2]>=1):return False
        if survey_rgb.shape!=(360,640,3) or survey_rgb.dtype!=np.uint8 or survey_depth_mm.shape!=(360,640) or survey_depth_mm.dtype!=np.uint16:return False
        u,v=(cue[:2]*[640,360]).astype(int)
        if not np.isclose(cue[2],survey_depth_mm[v,u]*.001,atol=1.e-6):return False
        try:self.ok=self.s.reset(survey_rgb,survey_depth_mm,cue,request)
        except (ValueError,AssertionError,IndexError):return False
        return self.ok
    def step(self, rgb, depth_mm, measured_q):
        """One pre-action 160x90 RGB-D, eight measured joints, per 50 ms. Returns
        a raw absolute 8-vector or None. Caller applies native actuator limits."""
        if not self.ok or self.t>=290:return None
        q=np.asarray(measured_q,dtype='f4');k=self.t%EXEC
        if k==0:self.chunk=self.s.step(rgb,depth_mm,q)
        else:self.s.track.update(rgb,depth_mm,q,self.t*.05,self.s.request)
        self.t+=1
        return self.chunk[k].copy()
