"""Focused tests; optionally run --replay DATA_ROOT for read-only test-split evidence."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

if __package__:
    from .world import WorldModel, Scene, Carton, Track, FIELDS, ReleaseEvidence, audit_release
    from .planner import Planner
else:
    from world import WorldModel, Scene, Carton, Track, FIELDS, ReleaseEvidence, audit_release
    from planner import Planner


class WorldTests(unittest.TestCase):
    def setUp(self):
        self.w=WorldModel(np.diag([100,100,1]),np.eye(4))
        self.rgb=np.zeros((20,20,3),np.uint8); self.rgb[2:5,1:4,0]=255
        self.rgb[10:13,6:9,2]=255
        self.z=np.full((20,20),1000,np.uint16); self.q=np.zeros(8)

    def update(self,t,color='red'):
        return self.w.update(self.rgb,self.z,self.q,t,color)

    def test_projection_request_and_expiry(self):
        s=self.update(0); np.testing.assert_allclose(s.target.xyz,[.02,.03,1]); self.assertFalse(s.release_allowed())
        b=self.update(.1,'blue'); np.testing.assert_allclose(b.target.xyz,[.07,.11,1]); self.z[:]=0
        stale=self.update(.2); self.assertEqual(stale.target,s.target.__class__(s.target.xyz,.1,s.target.spread))
        self.assertEqual(stale.features().shape,(32,)); self.assertEqual(len(FIELDS),32); self.assertEqual(stale.features().dtype,np.float32)
        self.assertEqual(stale.features()[3],0); self.assertIsNone(self.update(2).target)

    def test_release_event_bounds(self):
        from dataclasses import replace
        s=replace(self.update(0),carton=Carton((0,1,0,1),1.,1.2,.001,0))
        e=ReleaseEvidence((.1,.2,.1,.2),(0,1,0,1),1.0499,1.,True,True,0)
        self.assertTrue(audit_release(s,e)); self.assertFalse(s.release_allowed())
        for change in [dict(bottom_upper=1.05),dict(footprint_outer=(0,.2,.1,.2)),
                       dict(event_t=.1),dict(debounced_support_loss=False),dict(calibrated_bounds=False)]:
            self.assertFalse(audit_release(s,replace(e,**change)))
        self.assertFalse(audit_release(s)); self.assertFalse(audit_release(replace(s,target=None),e))

    def test_bad_input(self):
        self.update(0)
        with self.assertRaises(ValueError): self.update(0)
        with self.assertRaises(ValueError): self.update(1,'green')
        with self.assertRaises(ValueError): WorldModel(np.eye(3),np.diag([1,1,-1,1]))

    def test_phases_and_veto(self):
        p=Planner(lambda q:q[:3]); carton=(0,.2,0,.2); start=np.array([.3,.2,1.]); lifted=start+[0,0,.075]
        def step(t,xyz,tcp,color='red',visible=True):
            s=Scene(Track(tuple(xyz),t if visible else t-.2,.01),None,Carton(carton,1.,1.15,.001,t),tuple(np.r_[tcp,np.zeros(5)]),t,color)
            self.assertFalse(s.release_allowed()); return p.propose(s)
        self.assertEqual(step(0,start,start+[0,0,.2]).phase,'approach')
        self.assertEqual(step(.1,start,start+[0,0,.09]).phase,'align')
        self.assertEqual(step(.2,start,start).phase,'close')
        self.assertEqual(step(1.1,start,start).phase,'verify_lift')
        self.assertEqual(step(1.2,lifted,lifted).phase,'carry')
        self.assertEqual(step(1.3,lifted,lifted,visible=False).phase,'hold')
        self.assertEqual(step(1.4,[.1,.1,1.25],[.1,.1,1.25]).jaw,'hold')
        self.assertEqual(step(1.5,lifted,lifted,'blue').phase,'hold')


def replay(root):
    cam=json.loads((root.parent/'dataset-verification.json').read_text())['camera']
    K=[[cam['fx'],0,cam['cx']],[0,cam['fy'],cam['cy']],[0,0,1]]
    T=np.eye(4); T[:3,3]=cam['pos_world_m']; T[:3,:3]=np.asarray(cam['R_cam_to_world_MuJoCo'])@np.diag([1,-1,-1])
    counts=np.zeros(6,int); errors=[]; floors=[]
    for e in json.loads((root/'manifest.json').read_text())['episodes']:
        if e['split']!='test': continue
        w=WorldModel(K,T); planner=Planner(); first=None
        with np.load(root/e['file'],allow_pickle=False) as f:
            for rgb,z,q,t in zip(*(f[k] for k in ('rgb','depth_mm','qpos','t'))):
                s=w.update(rgb,z,q,t,e['color']); a=planner.propose(s)
                if first is None: first=s
                counts+=np.array([1,s.features()[3],s.features()[9],s.features()[19],a.phase=='approach',s.release_allowed()],int)
        # Evaluation only, opened after all decisions; compare reset visible surface XY, not GT at every tick.
        truth=json.loads((root/'receipts'/f"{e['seed']}.json").read_text())['layout']
        if first.target: errors.append(np.linalg.norm(np.asarray(first.target.xyz[:2])-truth[e['color']][:2])*1000)
        if first.carton: floors.append(first.carton.floor_z)
    print('frames,target_seen,other_seen,carton_seen,approach,release',counts.tolist())
    print('reset_target_xy_errors_mm',np.round(errors,2).tolist(),'floor_z_m',np.round(floors,5).tolist())


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--replay': replay(Path(sys.argv[2]))
    else: unittest.main()
