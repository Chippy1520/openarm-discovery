import numpy as np
import pytest
from .kinematics import urdf_fk
from .sensor_io import read_capture, measured_q
from .shadow import replay


def test_fk(tmp_path):
    names=[f'q{i}' for i in range(7)]
    body=''.join(f'<joint name="{j}" type="revolute"><origin xyz="1 0 0"/><axis xyz="0 0 1"/><parent link="l{i}"/><child link="l{i+1}"/></joint>' for i,j in enumerate(names))
    p=tmp_path/'fixture.urdf';p.write_text(f'<robot name="fixture">{body}</robot>'); f=urdf_fk(p,'l0','l7',names)
    np.testing.assert_allclose(f(np.zeros(7)),[7,0,0]);np.testing.assert_allclose(f([np.pi/2,0,0,0,0,0,0]),[1,6,0])
    with pytest.raises(ValueError): urdf_fk(p,'l0','l7',names[::-1])


def test_recorder(tmp_path):
    n=2;p=tmp_path/'capture.npz'; d=dict(rgb=np.zeros((n,90,160,3),'B'),depth_mm=np.zeros((n,90,160),'H'),q=np.zeros((n,8),'f4'),t=np.array([0.,.05]),survey_rgb=np.zeros((360,640,3),'B'),survey_depth_mm=np.zeros((360,640),'H'),K=np.eye(3),T_base_camera=np.eye(4));np.savez(p,**d)
    rows=list(replay(read_capture(p),'blue'));assert all(not r['motor_output'] and not r['release_allowed'] and r['planner']['phase']=='hold' for r in rows)
    np.savez(p,**d,action=d['q'])
    with pytest.raises(ValueError,match='fields'):read_capture(p)
    d['t'][1]=.01;np.savez(p,**d)
    with pytest.raises(ValueError,match='20 Hz'):read_capture(p)
    with pytest.raises(ValueError):measured_q(['a','a'],[1,2],['a'])
