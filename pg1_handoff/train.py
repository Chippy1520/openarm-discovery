"""Offline training and held-out evaluation. Run python -m pg1_handoff.train --help."""
import argparse
from bisect import bisect_right
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from .model import Config, OBS, Policy


class Episodes:
    def __init__(self, root, config, cache_episodes=4):
        self.root = Path(root).resolve()
        self.cfg = config
        manifest = (self.root/'manifest.json').read_bytes()
        digest = hashlib.sha256(manifest)
        self.rows = json.loads(manifest)['episodes']
        self.ends = {s: [] for s in ('train','val','test')}
        self.ids = {s: [] for s in self.ends}
        groups, files = {}, set()
        for i,row in enumerate(self.rows):
            split = row['split']; path = (self.root/row['file']).resolve()
            if not path.is_relative_to(self.root) or path in files:
                raise ValueError('escaped or duplicate episode file')
            files.add(path)
            for key in ('seed','layout_id','layout_seed','survey_sha256'):
                if key in row:
                    group = (key,json.dumps(row[key],sort_keys=True))
                    if groups.setdefault(group,split) != split:
                        raise ValueError('layout shared across splits')
            if 'seed' not in row: raise ValueError('missing layout seed')
            with path.open('rb') as f:
                actual = hashlib.file_digest(f,'sha256')
                if 'sha256' in row and actual.hexdigest() != row['sha256']:
                    raise ValueError('episode checksum mismatch')
                digest.update(actual.digest())
            with np.load(path,allow_pickle=False) as z:
                if set(z.files) != {*OBS,'action','t'}: raise ValueError('unexpected episode fields')
                t = z['t']; n = len(t)
                if t.shape != (n,) or not n or t.dtype != np.float64 or not np.isfinite(t).all() or (np.diff(t)<=0).any(): raise ValueError('invalid episode clock')
            self.ids[split].append(i)
            self.ends[split].append((self.ends[split][-1] if self.ends[split] else 0)+n)
        self.identity = digest.hexdigest()
        self.load = lru_cache(maxsize=cache_episodes)(self._load)

    def _load(self,i):
        with np.load(self.root/self.rows[i]['file'],allow_pickle=False) as z:
            data = {k:z[k] for k in (*OBS,'action')}
            n = len(z['t'])
        rgb,depth = data['rgb'],data['depth_mm']
        if rgb.ndim!=4 or rgb.shape[0]!=n or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8 or depth.shape!=rgb.shape[:-1] or depth.dtype!=np.uint16: raise ValueError('invalid RGB-D')
        for key,d in [('q',8),('world',32),('vlm',4),('action',8)]:
            a=data[key]
            if a.shape!=(n,d) or a.dtype!=np.float32 or not np.isfinite(a).all(): raise ValueError('invalid '+key)
        return data

    def size(self, split):
        return self.ends[split][-1] if self.ends[split] else 0

    def sample(self,split,index):
        ei = bisect_right(self.ends[split],index); i = self.ids[split][ei]
        t = index-(self.ends[split][ei-1] if ei else 0); data=self.load(i)
        before = np.arange(t-self.cfg.history+1,t+1); after = np.arange(t,t+self.cfg.chunk)
        n = len(data['q']); obs={k:data[k][before.clip(min=0)] for k in OBS}
        return obs,before>=0,data['action'][after.clip(max=n-1)],after<n

    def batch(self,split,indices,device):
        obs,h,a,v=zip(*(self.sample(split,int(j)) for j in indices))
        def tensor(xs): return torch.from_numpy(np.stack(xs)).to(device)
        return {k:tensor([x[k] for x in obs]) for k in OBS},tensor(h),tensor(a),tensor(v)

    def normalize(self, model):
        vals = []
        for i in self.ids['train']:
            with np.load(self.root/self.rows[i]['file'],allow_pickle=False) as z:
                vals.append(np.concatenate([z['q'],z['world'],z['action']],axis=1))
        a = np.concatenate(vals).astype(np.float64)
        for key, v in [('state',a[:,:40]),('action',a[:,40:])]:
            getattr(model,key+'_mean').copy_(torch.tensor(v.mean(0)))
            getattr(model,key+'_std').copy_(torch.tensor(v.std(0).clip(min=1e-4)))


@torch.inference_mode()
def evaluate(model,data,split,batch,device):
    model.eval(); total=torch.zeros(8,dtype=torch.float64); count=0; n=data.size(split)
    if not n: raise ValueError('empty '+split+' split')
    for j in range(0,n,batch):
        obs,h,a,v=data.batch(split,range(j,min(j+batch,n)),device)
        err=(model(obs,h)-a).abs()*v[...,None]; total+=err.double().sum((0,1)).cpu(); count+=int(v.sum())
    mae=total/count
    return dict(split=split,anchors=n,valid_chunk_steps=count,mae_per_action=mae.tolist(),arm_mae_rad=mae[:-1].mean().item(),jaw_mae=mae[-1].item(),normalized_mae=(mae/model.action_std.cpu()).mean().item())


def atomic(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        try:
            writer(f); f.flush(); os.fsync(f.fileno()); f.close(); os.replace(f.name,path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True); p.add_argument('--out',type=Path,required=True)
    mode=p.add_mutually_exclusive_group(); mode.add_argument('--resume',type=Path); mode.add_argument('--eval',type=Path)
    p.add_argument('--split',choices=['val','test'],default='test'); p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--width',type=int,default=64); p.add_argument('--chunk',type=int,default=12); p.add_argument('--history',type=int,default=8)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--beta',type=float,default=.01)
    p.add_argument('--eval-every',type=int,default=100); p.add_argument('--threads',type=int,default=2)
    p.add_argument('--cache-episodes',type=int,default=4,help='maximum decompressed episodes in RAM')
    a=p.parse_args(argv); a.out.mkdir(parents=True,exist_ok=True)
    if min(a.batch_size,a.steps,a.eval_every,a.threads,a.cache_episodes)<1: p.error('positive counts required')
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    saved=torch.load(a.eval or a.resume,map_location='cpu',weights_only=True) if a.eval or a.resume else None
    if saved and saved['version']!=1: raise ValueError('unsupported checkpoint')
    cfg=Config(**saved['config']) if saved else Config(width=a.width,chunk=a.chunk,history=a.history)
    data=Episodes(a.data,cfg,a.cache_episodes); model=Policy(cfg)
    if saved:
        if saved['data_sha256']!=data.identity: raise ValueError('manifest or episode changed')
        model.load_state_dict(saved['model'])
    elif (a.out/'last.pt').exists() or (a.out/'best.pt').exists(): raise ValueError('choose empty output or --resume')
    elif not data.size('train'): raise ValueError('empty train split')
    else: data.normalize(model)
    model.to(a.device)
    def report(name,metrics):
        text=json.dumps(metrics,sort_keys=True,allow_nan=False); print(text,flush=True); atomic(a.out/name,lambda f:f.write((text+'\n').encode()))
    if a.eval:
        result=evaluate(model,data,a.split,a.batch_size,a.device); report(f'eval-{a.split}.json',dict(step=saved['step'],**result)); return result
    if not data.size('val'): raise ValueError('validation split required for selection')
    optim=torch.optim.AdamW(model.parameters(),lr=a.lr); rng=torch.Generator().manual_seed(a.seed)
    step=0; best=math.inf
    if saved:
        if a.resume.resolve() != (a.out/'last.pt').resolve(): raise ValueError('resume last.pt in its original run directory')
        optim.load_state_dict(saved['optimizer']); step=saved['step']; best=saved['best']; a.beta=saved['beta']; a.batch_size=saved['batch_size']
        rng.set_state(saved['sampler_rng']); torch.set_rng_state(saved['torch_rng'])
        if a.device=='cuda' and saved['cuda_rng'] is not None: torch.cuda.set_rng_state(saved['cuda_rng'])
    if a.steps<step: raise ValueError('--steps is the total target, not additional updates')
    while step<a.steps:
        model.train(); indices=torch.randint(data.size('train'),(a.batch_size,),generator=rng)
        obs,h,act,v=data.batch('train',indices,a.device); optim.zero_grad(set_to_none=True)
        loss,l1,kl=model.objective(obs,h,act,v,a.beta); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); optim.step(); step+=1
        if step%a.eval_every and step!=a.steps: continue
        val=evaluate(model,data,'val',a.batch_size,a.device); improved=val['normalized_mae']<best; best=min(best,val['normalized_mae'])
        metrics=dict(step=step,train_loss=loss.item(),train_l1=l1.item(),train_kl=kl.item(),validation=val,best=best)
        ck=dict(version=1,config=vars(cfg),model=model.state_dict(),optimizer=optim.state_dict(),step=step,best=best,beta=a.beta,batch_size=a.batch_size,data_sha256=data.identity,sampler_rng=rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if a.device=='cuda' else None,metrics=metrics)
        if improved: atomic(a.out/'best.pt',lambda f:torch.save(ck,f))
        atomic(a.out/'last.pt',lambda f:torch.save(ck,f)); report('metrics.json',metrics)


if __name__=='__main__': main()
