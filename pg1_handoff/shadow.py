"""Replay sensors, not commands. JSONL outputs are diagnostics, never motor targets."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from .world import WorldModel
from .planner import Planner
from .sensor_io import read_capture


def replay(d,request,stream=None,cue=None,fk=None):
    wm=WorldModel(d['K'],d['T_base_camera']); planner=Planner(fk)
    if stream is not None: stream.reset()
    for rgb,z,q,t in zip(d['rgb'],d['depth_mm'],d['q'],d['t']):
        s=wm.update(rgb,z,q,t,request); a=planner.propose(s)
        row={'t':float(t),'world':s.features().tolist(),'planner':asdict(a),'release_allowed':s.release_allowed(),'act':None,'motor_output':False}
        # A model never gains physical authority through this diagnostic boundary.
        if stream is not None and cue is not None and cue[3]==1 and s.target is not None and s.target.seen_at==s.t and s.carton is not None and s.carton.seen_at==s.t:
            y=stream.step(dict(rgb=rgb,depth_mm=z,q=q,world=s.features(),vlm=cue))
            if not np.isfinite(y).all(): raise ValueError('nonfinite ACT prediction')
            row['act']=y[0].tolist()  # diagnostic prediction; not authorized
        elif stream is not None:
            stream.reset()  # do not carry an invented history across a missing observation
        yield row


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('capture'); p.add_argument('--request',choices=['red','blue'],required=True); p.add_argument('--checkpoint',type=Path); p.add_argument('--qwen-port',type=int); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--urdf',type=Path); p.add_argument('--base-link'); p.add_argument('--tcp-link'); p.add_argument('--arm-joints',nargs=7)
    a=p.parse_args(); fk=None; kin=(a.urdf,a.base_link,a.tcp_link,a.arm_joints)
    if any(kin):
        if not all(kin): p.error('supply all four FK options together')
        from .kinematics import urdf_fk
        fk=urdf_fk(*kin)
    if bool(a.checkpoint)!=bool(a.qwen_port): p.error('Path B needs both a trusted checkpoint and a loopback Qwen server')
    d=read_capture(a.capture); cue=stream=None; source='not_requested'
    if a.checkpoint:
        from .live_vlm import ground
        from .model import Stream,load_policy
        stream=Stream(load_policy(a.checkpoint)); cue,source=ground(d['survey_rgb'],d['survey_depth_mm'],a.request,a.qwen_port)
    with a.out.open('x') as f:
        for row in replay(d,a.request,stream,cue,fk):
            print(json.dumps(dict(row,vlm_source=source),allow_nan=False),file=f)
    print(f'{len(d["t"])} read-only observations; predictions saved to {a.out}. No motor output.')

if __name__=='__main__': main()
