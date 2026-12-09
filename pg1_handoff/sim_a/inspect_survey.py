"""Inspect the initial stationary survey in a local recorder NPZ. No policy or motor output."""
import argparse
import json

import cv2
import numpy as np

from ..sensor_io import read_capture
from .vision import Tracker


def inspect(capture, request):
    data = read_capture(capture)
    # Stored intrinsics describe the 160x90 frames; the initial survey is 640x360.
    K = np.asarray(data['K'], dtype=float).copy()
    K[:2] *= 2
    K[:2, 2] += .5
    rgb = cv2.resize(data['survey_rgb'], (320, 180), interpolation=cv2.INTER_AREA)
    z = cv2.resize(data['survey_depth_mm'], (320, 180), interpolation=cv2.INTER_NEAREST_EXACT)
    tracker = Tracker(request, K, data['T_base_camera'])
    frame = tracker.update(rgb, z, 0)
    return {'request': request, 'cube_center_m': None if frame.center is None else frame.center.tolist(),
            'carton_floor_center_m': None if frame.floor is None else frame.floor.tolist(),
            'carton_rim_z_m': frame.rim_z, 'motion_authorized': False,
            'scope': 'one survey; compare against independent measurements'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture'); p.add_argument('--request', choices=['red', 'blue'], required=True)
    a = p.parse_args(); print(json.dumps(inspect(a.capture, a.request), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
