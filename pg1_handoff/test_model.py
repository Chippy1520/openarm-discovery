"""Synthetic CPU interface checks; never a robotics performance benchmark."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .model import Config, OBS, Policy, Stream, load_policy
from .train import Episodes, main


class SyntheticCPU(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(9)
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); self.root=Path(tmp.name)
        rng=np.random.default_rng(31); rows=[]
        for i,split in enumerate(['train','val','test']):
            t=5; f=f'{i}.npz'; rows.append(dict(file=f,split=split,seed=i))
            def floats(d): return rng.normal(i,.2,(t,d)).astype('f')
            cue=rng.random((t,4)).astype('f'); cue[:,3]=1
            np.savez(self.root/f,rgb=rng.integers(256,size=(t,15,20,3),dtype='B'),depth_mm=rng.integers(1000,size=(t,15,20),dtype='H'),q=floats(8),world=floats(32),action=floats(8),vlm=cue,t=np.arange(t,dtype='d')/30)
        self.manifest=self.root/'manifest.json'; self.manifest.write_text(json.dumps(dict(episodes=rows)))
        self.cfg=Config(width=16,history=3,chunk=3)

    def test_contract(self):
        ds=Episodes(self.root,self.cfg); model=Policy(self.cfg); ds.normalize(model)
        ep=ds.load(0); np.testing.assert_allclose(model.action_mean,ep['action'].mean(0),atol=1e-6)
        obs,h,a,v=ds.sample('train',0); self.assertEqual(h.tolist(),[False,False,True]); np.testing.assert_equal(a,ep['action'][:3]); self.assertEqual(set(obs),set(OBS))
        obs,h,a,v=ds.sample('train',4); self.assertEqual(v.tolist(),[True,False,False]); np.testing.assert_equal(obs['q'],ep['q'][2:5])
        rows=json.loads(self.manifest.read_text()); rows['episodes'][1]['seed']=0; self.manifest.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError,'shared'): Episodes(self.root,self.cfg)
        rows['episodes'][1]['seed']=1; self.manifest.write_text(json.dumps(rows)); np.savez(self.root/'0.npz',oracle=1,**ep,t=np.arange(5,dtype='d'))
        with self.assertRaisesRegex(ValueError,'fields'): Episodes(self.root,self.cfg)

    def test_stream(self):
        ds=Episodes(self.root,self.cfg); model=Policy(self.cfg); stream=Stream(model); ep=ds.load(0)
        for j in range(5):
            sample={k:ep[k][j] for k in OBS}; chunk=stream.step(sample); obs,h,_,_=ds.batch('train',[j],'cpu')
            np.testing.assert_allclose(chunk,model(obs,h)[0].detach(),atol=2e-6)
            if j==0: first=chunk.copy()
        stream.reset(); np.testing.assert_equal(first,stream.step({k:ep[k][0] for k in OBS}))
        with self.assertRaises(ValueError): stream.step(sample|{'action':ep['action'][0]})

    def test_train_resume_eval(self):
        a=self.root/'a'; b=self.root/'b'
        def run(out,n,*args):
            return main(['--data',str(self.root),'--out',str(out),'--steps',str(n),'--width','16','--history','3','--chunk','3','--batch-size','2','--threads','1','--eval-every','1',*args])
        run(a,2); run(b,1); run(b,2,'--resume',str(b/'last.pt'))
        ka,kb=[torch.load(path/'last.pt',weights_only=True) for path in (a,b)]; self.assertEqual(ka['metrics'],kb['metrics'])
        for k,w in ka['model'].items(): torch.testing.assert_close(w,kb['model'][k],rtol=0,atol=0)
        self.assertTrue((a/'metrics.json').exists()); result=run(b,2,'--eval',str(b/'best.pt')); self.assertEqual(result['anchors'],5); self.assertEqual(result['valid_chunk_steps'],12)
        model=load_policy(b/'best.pt'); stream=Stream(model); ep=Episodes(self.root,self.cfg).load(2); self.assertEqual(stream.step({k:ep[k][0] for k in OBS}).shape,(3,8))
        self.manifest.write_text(self.manifest.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'changed'): run(b,3,'--resume',str(b/'last.pt'))


if __name__=='__main__': unittest.main()
