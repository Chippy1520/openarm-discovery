import numpy as np
import pytest
from .sim_a.controller import Controller
from .sim_a.vision import Tracker
from .sim_a.inspect_survey import inspect


def test_missing_survey_never_reaches():
    class Stationary:
        def fk(self, q): return np.zeros(3)
        def ik(self, p, q): raise AssertionError('blank scene must not request a reach')
    K = np.array([[100, 0, 159.5], [0, 100, 89.5], [0, 0, 1.]])
    tracker = Tracker('red', K, np.eye(4)); ctl = Controller(Stationary())
    q = np.r_[np.zeros(7), .069]
    while not ctl.stop:
        f = tracker.update(np.zeros((180,320,3), 'u1'), np.zeros((180,320), 'u2'), ctl.tick) if ctl.wants_frame() else None
        np.testing.assert_array_equal(ctl.step(q, f), q)
    assert ctl.stop == 'insufficient fresh survey' and ctl.tick == 10


def test_stationary_inspection_is_data_only(tmp_path):
    p = tmp_path/'blank.npz'; K = np.array([[80.,0,79.5],[0,80.,44.5],[0,0,1.]])
    np.savez(p, rgb=np.zeros((2,90,160,3),'u1'), depth_mm=np.zeros((2,90,160),'u2'),
             survey_rgb=np.zeros((360,640,3),'u1'), survey_depth_mm=np.zeros((360,640),'u2'),
             q=np.zeros((2,8)), t=np.array([1.,1.05]), K=K, T_base_camera=np.eye(4))
    r = inspect(p, 'blue'); assert r['cube_center_m'] is None and r['carton_floor_center_m'] is None
    assert r['motion_authorized'] is False and 'action' not in r
    with pytest.raises(ValueError): Tracker('green', K, np.eye(4))
    with pytest.raises(ValueError): Tracker('blue', K, np.zeros((4,4)))
