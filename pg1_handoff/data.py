"""Sanitize verified PG1 v1 demonstrations. See DATA.md for invocation."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
import shutil
import numpy as np
from .world import WorldModel
from .vlm import survey_cue

# The verified collector samples before issuing the command. Pin its release and calibration.
SOURCE = 'de72d8c6421f5aee81f257a78eece2786ac176d4baf36a5e5be9285ec8d624a5'
CAL = 'b46adfcea7a7e5250102fd99346934fc354f25245007a2df6ee8dedc5c8068ee'
SCHEMA = {'rgb': ('u1',(90,160,3)), 'depth_mm': ('u2',(90,160)), 'q': ('f4',(8,)), 't': ('f8',()), 'action': ('f4',(8,)), 'world': ('f4',(32,)), 'vlm': ('f4',(4,))}
SPLITS = ('train','val','test')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def write(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def validate(d, keys):
    require(set(d)==set(keys),'unexpected fields')
    t = d['t']; n = len(t)
    for k in keys:
        dt, shape = SCHEMA[k]; a = d[k]
        require(a.dtype==np.dtype(dt) and a.shape==(n,*shape), 'invalid '+k)
        if a.dtype.kind=='f':
            require(np.isfinite(a).all(),'nonfinite '+k)
    require(n and np.all(np.diff(t)>0),'nonmonotonic timestamps')
    if 'vlm' in keys:
        v=d['vlm']; require(np.all(v==v[:1]), 'changing survey cue')
        require(np.all(v==0) or (v[0,3]==1 and np.all((v[0,:2]>=0)&(v[0,:2]<1)) and v[0,2]>0), 'invalid cue')


def calibrated(camera):
    c=camera
    K=np.array([[c['fx'],0,c['cx']],[0,c['fy'],c['cy']],[0,0,1.]])
    T=np.eye(4); T[:3,:3]=np.array(c['R_cam_to_world_MuJoCo']) @ np.diag([1,-1,-1]); T[:3,3]=c['pos_world_m']
    return K,T


def features(rgb,depth,q,t,request,K,T):
    tracker=WorldModel(K,T)
    return np.stack([tracker.update(a,b,c,d,request).features() for a,b,c,d in zip(rgb,depth,q,t,strict=True)])


def groups(rows):
    for key in ('seed','file','survey_sha256'):
        require(len({r[key] for r in rows})==len(rows),'duplicate episode group: '+key)
    require({r['split'] for r in rows}==set(SPLITS),'missing/invalid split')


def verify(root):
    m=json.loads((root/'manifest.json').read_bytes()); rows=m['episodes']; groups(rows)
    stats={s:{'episodes':0,'rows':0,'requests':Counter(),'cue_status':Counter(),'valid_rows':0} for s in SPLITS}
    for r in rows:
        path=(root/r['file']).resolve(); require(path.is_relative_to(root.resolve()) and sha(path)==r['sha256'],'episode checksum')
        with np.load(path,allow_pickle=False) as z:
            require(set(z.files)==set(SCHEMA),'unexpected fields')
            d=dict(z); validate(d,SCHEMA); n=len(d['t']); valid=int(d['vlm'][:,3].sum())
        require(n==r['rows'] and (valid==n)==(r['cue_status']=='real_qwen'),'cue/count mismatch')
        s=stats[r['split']]; s['episodes']+=1; s['rows']+=n; s['requests'][r['request']]+=1; s['cue_status'][r['cue_status']]+=1; s['valid_rows']+=valid
    return dict(manifest_sha256=sha(root/'manifest.json'),splits=stats,unique_seeds=len(rows),unique_surveys=len(rows),episode_checksums_verified=len(rows),arrays=list(SCHEMA))


def build(local,out):
    source=local/'data'; mf=source/'manifest.json'; cf=local/'dataset-verification.json'; cache=local/'qwenpilot/predictions'
    require(sha(mf)==SOURCE and sha(cf)==CAL,'unrecognized source or calibration'); require(cache.is_dir(),'missing cache directory')
    meta=json.loads(mf.read_bytes()); groups(meta['episodes']); K,T=calibrated(json.loads(cf.read_bytes())['camera'])
    require(not out.exists(),'destination already exists'); out.parent.mkdir(parents=True,exist_ok=True); tmp=Path(tempfile.mkdtemp(prefix='.sanitizing-',dir=out.parent)); rows=[]
    try:
        (tmp/'episodes').mkdir()
        for e in meta['episodes']:
            ep=source/e['file']; survey=source/e['survey']; require(sha(ep)==e['sha256'] and sha(survey)==e['survey_sha256'],'source checksum')
            with np.load(ep,allow_pickle=False) as z:
                d={k:z['qpos' if k=='q' else k] for k in ('rgb','depth_mm','q','t','action')}
            validate(d,('rgb','depth_mm','q','t','action')); n=len(d['t']); require(n==e['rows'],'source row count')
            with np.load(survey,allow_pickle=False) as z:
                cue,status=survey_cue(z['rgb'],z['depth_mm'],e['color'],e['seed'],cache)
            d['vlm']=np.tile(cue,(n,1)); d['world']=features(d['rgb'],d['depth_mm'],d['q'],d['t'],e['color'],K,T)
            validate(d,SCHEMA); dest=tmp/e['file']; np.savez_compressed(dest,**d)
            call=cache/f"{e['seed']}-{e['color']}.json"
            rows.append(dict(file=e['file'],split=e['split'],seed=e['seed'],request=e['color'],rows=n,sha256=sha(dest),source_sha256=e['sha256'],survey_sha256=e['survey_sha256'],call_sha256=sha(call) if call.exists() else None,cue_status=status))
        write(tmp/'manifest.json',dict(version=1,source_manifest_sha256=SOURCE,calibration_sha256=CAL,K=K.tolist(),T_base_camera=T.tolist(),code={k:sha(Path(__file__).with_name(k+'.py')) for k in ('world','vlm','data')},episodes=rows))
        report=verify(tmp); write(tmp/'verification.json',report); tmp.rename(out); return report
    finally:
        if tmp.exists(): shutil.rmtree(tmp)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path); p.add_argument('--source-local',type=Path); a=p.parse_args()
    os.umask(0o077); print(json.dumps(build(a.source_local,a.out) if a.source_local else verify(a.out),indent=2))
