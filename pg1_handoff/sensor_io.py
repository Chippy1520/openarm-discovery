"""Boundary between the robot recorder and both shadow policies; no teacher fields."""
import json
from pathlib import Path
import numpy as np

KEYS = {'rgb','depth_mm','q','t','K','T_base_camera','survey_rgb','survey_depth_mm'}

def read_capture(path):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != KEYS:
            raise ValueError('unexpected capture fields (no actions, cues, votes or object poses)')
        d = {k: z[k] for k in KEYS}
    n = len(d['t'])
    if not 0 < n <= 2000 or d['t'].shape != (n,) or not np.isfinite(d['t']).all():
        raise ValueError('invalid clock')
    dt = np.diff(d['t'])
    if np.any((dt < .040) | (dt > .060)):
        raise ValueError('need continuous, synchronized ~20 Hz data; reset after a gap')
    if d['rgb'].shape != (n,90,160,3) or d['depth_mm'].shape != (n,90,160):
        raise ValueError('expected aligned 160x90 policy exposures')
    if d['survey_rgb'].shape != (360,640,3) or d['survey_depth_mm'].shape != (360,640):
        raise ValueError('need a 640x360 survey of the initial scene')
    if any(d[k].dtype != np.uint8 for k in ('rgb','survey_rgb')) or any(d[k].dtype != np.uint16 for k in ('depth_mm','survey_depth_mm')):
        raise ValueError('RGB8/Z16 millimetres required')
    if d['q'].shape != (n,8) or not np.isfinite(d['q']).all():
        raise ValueError('need seven measured radians plus measured full gap in metres')
    return d


def recorder_config(path):
    cfg = json.loads(Path(path).read_text()); names = cfg['joint_names']
    if len(names) != 8 or len(set(names)) != 8 or any(not isinstance(s,str) or not s.strip() for s in names):
        raise ValueError('seven ordered joints plus one calibrated prismatic full-gap channel required')
    if not cfg.get('calibration_id') or not cfg.get('color_optical_frame'):
        raise ValueError('provide a signed-off calibration ID and rectified color optical frame')
    return cfg


def measured_q(names, positions, order):
    if len(names)!=len(positions) or len(names)!=len(set(names)):
        raise ValueError('ambiguous joint state')
    values = dict(zip(names,positions)); q = np.array([values[j] for j in order], np.float32)
    if not np.isfinite(q).all() or q[-1] < 0:
        raise ValueError('invalid measured joints/full jaw gap')
    return q
