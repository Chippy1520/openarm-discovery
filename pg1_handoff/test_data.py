import json
from pathlib import Path
import numpy as np
import pytest
from . import data, vlm


def clock(n=3):
    return {k:np.zeros((n,*shape),dtype=dt) for k,(dt,shape) in data.SCHEMA.items()} | {'t':np.arange(n)*.05}


@pytest.mark.parametrize('bad', [[0.,.1,.1],[0.,.1,.05],[0.,np.nan,.1]])
def test_clock(bad):
    d=clock(); d['t'][:]=bad
    with pytest.raises(ValueError): data.validate(d,data.SCHEMA)


@pytest.mark.parametrize('bad',['cue_uv','layout','success','phase','focus_rgb'])
def test_reject_extra(bad):
    with pytest.raises(ValueError): data.validate(clock()|{bad:0},data.SCHEMA)


def test_shape_and_split():
    d=clock(); d['action']=d['action'][:,:7]
    with pytest.raises(ValueError): data.validate(d,data.SCHEMA)
    rows=[dict(seed=i,file=str(i),survey_sha256=str(i),split=s) for i,s in enumerate(data.SPLITS)]
    data.groups(rows)
    for key in ('seed','file','survey_sha256'):
        with pytest.raises(ValueError): data.groups([rows[0],rows[1],rows[2]|{key:rows[0][key]}])


def test_world_prefix():
    d=clock(); d['rgb'][:,35:40,75:80,0]=255; d['depth_mm'][:]=800
    def run(n): return data.features(*(d[k][:n] for k in ('rgb','depth_mm','q','t')),'red',np.eye(3),np.eye(4))
    first=run(2); d['q'][2]=1; d['rgb'][2]=0
    np.testing.assert_array_equal(run(3)[:2],first)


def test_absent_call(tmp_path):
    cue,status=vlm.survey_cue(np.zeros((360,640,3),'u1'),np.zeros((360,640),'u2'),'red',42,tmp_path)
    assert status=='no_call' and not cue.any()


def test_recorded_call_if_available(tmp_path):
    import os
    local=os.environ.get('PG1_SOURCE_LOCAL')
    if not local: pytest.skip('provide PG1_SOURCE_LOCAL for authentic-call regression')
    local=Path(local); e=json.loads((local/'data/manifest.json').read_text())['episodes'][0]
    filename=f"{e['seed']}-{e['color']}.json"; raw=json.loads((local/'qwenpilot/predictions'/filename).read_text()); path=tmp_path/filename
    with np.load(local/'data'/e['survey']) as z: rgb,depth=z['rgb'],z['depth_mm']
    # Cached convenience outputs are not decision inputs.
    path.write_text(json.dumps(raw|{'letter':'N','uv':[0,0]}))
    cue,status=vlm.survey_cue(rgb,depth,e['color'],e['seed'],tmp_path)
    assert status=='real_qwen' and cue[3]==1
    np.testing.assert_array_equal(cue[:2],np.asarray(raw['uv'],'f4'))
    with pytest.raises(ValueError): vlm.survey_cue(rgb^1,depth,e['color'],e['seed'],tmp_path)
    raw['server_response']['choices'][0]['message']['content']='N';path.write_text(json.dumps(raw))
    cue,status=vlm.survey_cue(rgb,depth,e['color'],e['seed'],tmp_path)
    assert status=='abstained' and not cue.any()
