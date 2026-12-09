"""Offline audit of the new 25-layout bank. No worker, actor, inference or service calls.
Trust anchors: the tested handoff manifest and its native pins. Reuse ONLY the kit's
pure candidates() and prepare() to reconstruct the survey order and wire request.
Times and decoder hooks are worker observations, not independent instrumentation.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
SEEDS = list(range(648747, 648772))
COLORS = ['red', 'blue']
ACTORS = ['A7a', 'B7a']
MANIFEST = '01ad1e5f57e567facf474d68be87bc887f35039013ffa15b49cd0e7ac949a85c'
MODEL = 'Qwen3-VL-2B-Instruct'


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def unique(pairs):
    d = dict(pairs)
    need(len(d) == len(pairs), 'duplicate JSON key')
    return d


def parse(text):
    def reject(value):
        raise ValueError(value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=reject)


def load(p):
    return parse(p.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kit_files(kit):
    data = (kit/'manifest.json').read_bytes()
    need(digest(data) == MANIFEST, 'not the shipped manifest')
    pins = parse(data)
    for name, expected in pins.items():
        need(digest((kit/name).read_bytes()) == expected, 'wrong kit file: '+name)
    return pins


def native(sim, kit):
    pins = load(kit/'native.json')
    for p in [sim/'teacher.py', sim/'workspace.py', sim/'head.py', sim.parent/'rig/local/PG1-full.xml']:
        need(digest(p.read_bytes()) == pins[p.name], 'wrong native file: '+p.name)
    sys.path.insert(0, str(sim.resolve()))
    from workspace import World
    for name in ('teacher', 'workspace'):
        need(Path(sys.modules[name].__file__ or '').resolve() == (sim/(name+'.py')).resolve(), 'wrong import: '+name)
    return World()


def replay(base, row, r, world):
    import numpy as np
    data = base.with_suffix('.npy').read_bytes()
    r['tape_sha256'] = digest(data)
    need(r['tape_sha256'] == row['tape'], 'NPY digest mismatch')
    stream = io.BytesIO(data)
    tape = np.load(stream, allow_pickle=False)
    n = row['ticks']
    need(type(n) is int and 0 <= n <= (400 if r['actor']=='A7a' else 290), 'tick count')
    need(tape.dtype == np.float64 and tape.shape == (n,8) and np.isfinite(tape).all() and stream.tell()==len(data), 'invalid command sequence')
    r.update(ticks=n, action_sha256=digest(tape.tobytes()))
    need(world is not None, 'native replay unavailable')
    world.reset(r['seed'], r['color'])
    r['native_start'] = digest(world.d.qpos.tobytes()+world.d.qvel.tobytes())
    need(r['native_start']==row['start_state'], 'native start mismatch')
    for command in tape:
        world.step(command)
    score = world.score()
    r['native_score'] = score
    canonical = lambda obj: json.dumps(obj, sort_keys=True, allow_nan=False)
    need(score['ticks']==n and canonical(row['score'])==canonical(score), 'native score mismatch')
    r.update(exact_replay=True, placement=bool(score['success'] and not score['errors']),
             forbidden=[e for e in score['errors'] if e.startswith('collision:') or e in
                        ('nonfinger target contact','carton displaced','distractor displaced')])


def act(row, r):
    n, ts, count, accepted = (row[k] for k in ('ticks','decode_ticks','act_decodes','accepted'))
    need(type(accepted) is bool and type(n) is int and 0<=n<=290, 'ACT status')
    need(type(ts) is list and all(type(t) is int for t in ts) and type(count) is int and count==len(ts), 'ACT hook count')
    expected = list(range(0,n,4))
    # A failed step can have decoded at tick n before an action was appended.
    schedules = [expected]
    if row['runtime_error'] and n<290 and n%4==0:
        schedules.append(expected+[n])
    need(ts in schedules and (accepted or (n==0 and not ts)), 'ACT hook schedule/refusal mismatch')
    full = n==290 and ts==list(range(0,290,4))
    need(full or row['runtime_error'], 'incomplete B worker without error')
    r.update(accepted=accepted, decode_ticks=ts, act_decodes=count, act_full=full)


def live(run, key, row, r, helpers, selector_sha, server):
    import numpy as np
    path = run/'inputs'/(key+'.json'); dest = run/'receipts'/path.name
    obs = load(path)
    need(obs['seed']==r['seed'] and obs['request']==r['color'], 'survey case identity')
    rgb, z = [np.load(path.with_suffix('.'+k+'.npy'), allow_pickle=False) for k in ('rgb','depth')]
    need(rgb.shape==(360,640,3) and rgb.dtype==np.uint8 and z.shape==(360,640) and z.dtype==np.uint16, 'survey format')
    for k, arr in [('rgb',rgb),('depth',z)]:
        h = digest(arr.tobytes()); need(obs[k+'_sha256']==h, k+' hash'); r[k+'_sha256']=h
    need(helpers is not None, 'verified receipt helpers unavailable')
    candidates, prepare = helpers
    need(obs['proposals']==[uv.tolist() for uv in candidates(rgb,z,r['seed'])], 'proposal regeneration mismatch')
    try:
        _, body, image = prepare(path)
    except ValueError as exc:
        # Pre-HTTP rejection: require independently reproduced sensor failure and worker traceback.
        need(str(exc) in ('invalid proposals','invalid depth or crop','duplicate candidates','unrecognized observation','duplicate color observations') and
             (row['runtime_error'] or '').rstrip().endswith('ValueError: '+str(exc)) and not dest.exists() and
             row['accepted'] is False and row['model_id'] is None and not {'request_time','reply_time'}.intersection(row), 'unsupported pre-request failure: '+str(exc))
        r.update(target_correct=False, cue='invalid_survey'); return
    rc = load(dest)
    need(all(rc[k]==v for k,v in obs.items()), 'receipt survey mismatch')
    prompt = body['messages'][0]['content'][1]['text']
    wire_hash = digest(json.dumps(body).encode())
    need((rc['prompt'],rc['body_sha256'],rc['image_png_sha256'],rc['selector_sha256'],rc['method']) ==
         (prompt,wire_hash,digest(image),selector_sha,'b5-qwen2b-natural-v1'), 'receipt request mismatch')
    raw = parse(rc['response_body']); mid=raw['id']; choices=raw['choices']
    need(raw['model']==MODEL and len(choices)==1 and choices[0]['message']['role']=='assistant' and isinstance(mid,str) and mid.strip() and mid==row['model_id'], 'raw response identity')
    sent, end = row['request_time'], row['reply_time']
    need(all(type(t) in (int,float) and math.isfinite(t) for t in (sent,end)) and server['start']<=sent<end and
         type(raw['created']) is int and int(sent)<=raw['created']<=int(end), 'response timestamp mismatch')
    ch = choices[0]; text = ch['message']['content'].strip()
    letter = text if ch['finish_reason']=='stop' and text in ('A','B') else 'N'
    uv = None if letter=='N' else obs['proposals']['AB'.index(letter)]
    need((rc['letter'],rc['uv'])==(letter,uv), 'raw reply/selection mismatch')
    correct = letter!='N' and f'{letter}: {r["color"]} cube' in prompt.splitlines()
    if letter=='N':
        need(not row['accepted'] and (row['runtime_error'] or '').rstrip().endswith('ValueError: invalid live binding'), 'invalid cue was not rejected')
    if (row['runtime_error'] or '').rstrip().endswith('ValueError: actor refused cue'):
        need(letter!='N' and row['accepted'] is False, 'refusal contradicts recorded cue/acceptance')
    r.update(model_id=mid, raw_sha256=digest(rc['response_body'].encode()), body_sha256=wire_hash,
             image_png_sha256=digest(image), server_created=raw['created'],
             request_time=sent,reply_time=end,response_seconds=end-sent, letter=letter,
             target_correct=correct, cue='invalid_reply' if letter=='N' else 'correct' if correct else 'wrong_target')


def summary(rows):
    counts={}
    for actor in ACTORS:
        group=[r for r in rows if r['actor']==actor]; counts[actor]={}
        for color in ['all',*COLORS]:
            g=[r for r in group if color=='all' or r['color']==color]
            counts[actor][color]=dict(total=len(g), exact=sum(r['exact_replay'] for r in g),
                native_placements=sum(r['placement'] is True for r in g), passed=sum(r['outcome']=='placed' for r in g),
                failed=sum(r['outcome']=='failed' for r in g), unknown=sum(r['outcome']=='unknown' for r in g),
                forbidden_rows=sum(bool(r.get('forbidden')) for r in g), runtime_errors=sum(bool(r.get('runtime_error')) for r in g),
                native_errors=dict(Counter(e for r in g for e in r.get('native_score',{}).get('errors',[]))))
    b=[r for r in rows if r['actor']=='B7a']; times=[r['response_seconds'] for r in b if 'response_seconds' in r]
    stages: dict={k:dict(yes=sum(r.get(k) is True for r in b), no=sum(r.get(k) is False for r in b), unknown=sum(r.get(k) is None for r in b)) for k in ('target_correct','accepted','act_full')}
    stages.update(decoder_forwards=sum(r.get('act_decodes',0) for r in b),unique_response_ids=len({r['model_id'] for r in b if 'model_id' in r}),
                  response_seconds=dict(n=len(times),median=statistics.median(times) if times else None,min=min(times,default=None),max=max(times,default=None)))
    return counts,stages


def audit(run, kit, sim):
    issues=[]; rows=[]
    def attempt(errors, label, fn):
        try:
            return fn()
        except Exception as exc:
            errors.append(f'{label}: {type(exc).__name__}: {exc}')
    def protocol():
        p=load(run/'protocol.json'); need(p['seeds']==SEEDS and all(type(s) is int for s in p['seeds']) and p['colors']==COLORS,'wrong new-case bank')
    attempt(issues,'protocol',protocol)
    pins=attempt(issues,'kit',lambda:kit_files(kit)); helpers=world=None
    if pins:
        helpers=attempt(issues,'helpers',lambda:(module('survey_order',kit/'pg1_handoff/vlm.py').candidates,module('survey_request',kit/'select_qwen.py').prepare))
        world=attempt(issues,'native',lambda:native(sim,kit))
    server=attempt(issues,'server',lambda:load(run/'server.json'))
    if server is not None:
        attempt(issues,'service identity',lambda:need(math.isfinite(server['start']) and any(m['id']==MODEL for m in server['models']['data']), 'wrong model/session'))
    keys={f'{s}-{c}' for s in SEEDS for c in COLORS}
    for actor in ACTORS:
        for suffix in ('.json','.npy'):
            actual={p.stem for p in (run/actor).glob('*'+suffix) if p.name!='imports.json'}
            if actual-keys: issues.append(f'{actor}: extra {suffix} cases {sorted(actual-keys)}')
        for seed in SEEDS:
            for color in COLORS:
                key=f'{seed}-{color}'; base=run/actor/key
                r=dict(actor=actor,seed=seed,color=color,exact_replay=False,placement=None,issues=[]); rows.append(r)
                def record():
                    row=load(base.with_suffix('.json')); need(row['seed']==seed and row['request']==color,'row identity')
                    err=row['runtime_error']; need(err is None or isinstance(err,str) and err.strip(),'invalid runtime_error')
                    r.update(runtime_error=err,recorded_start=row['start_state']); return row
                row=attempt(r['issues'],'record',record)
                if row is None: continue
                attempt(r['issues'],'replay',lambda:replay(base,row,r,world))
                if actor=='B7a':
                    attempt(r['issues'],'ACT',lambda:act(row,r))
                    attempt(r['issues'],'receipt',lambda:live(run,key,row,r,helpers,(pins or {}).get('select_qwen.py'),server))
    b=[r for r in rows if r['actor']=='B7a']; prev=None
    for r in b:
        if 'request_time' in r:
            if prev is not None and r['request_time']<prev: r['issues'].append('overlapping/out-of-order sequential responses')
            prev=r['reply_time']
    for field in ('model_id','raw_sha256','rgb_sha256','depth_sha256'):
        groups=defaultdict(list)
        for r in b:
            if field in r: groups[r[field]].append(r)
        for group in groups.values():
            # Color requests share a reset image, not a server response.
            duplicate=len(group)>1 if field in ('model_id','raw_sha256') else len({r['seed'] for r in group})>1
            if duplicate:
                for r in group: r['issues'].append('reused '+field)
    for a,bb in zip(b[::2],b[1::2]):
        for field in ('rgb_sha256','depth_sha256'):
            if field in a and field in bb and a[field]!=bb[field]:
                for r in (a,bb): r['issues'].append('same-seed surveys differ: '+field)
    paired=dict(both=0,A_only=0,B_only=0,neither=0,unknown=0); matched=0
    for a,bb in zip(rows[:len(b)],b):
        same=a.get('recorded_start') is not None and a['recorded_start']==bb.get('recorded_start')
        matched+=same
        for r in (a,bb):
            r['paired_start_equal']=same
            if not same: r['issues'].append('unmatched actor start')
            r['outcome']='unknown' if r['issues'] or not r['exact_replay'] else ('placed' if r['placement'] and not r['runtime_error'] and (r['actor']=='A7a' or (r['target_correct'] and r['accepted'] and r['act_full'])) else 'failed')
        x,y=a['outcome'],bb['outcome']; paired['unknown' if 'unknown' in (x,y) else 'both' if x==y=='placed' else 'A_only' if x=='placed' else 'B_only' if y=='placed' else 'neither']+=1
    counts,stages=summary(rows)
    return dict(schema='paired-100/v1',integrity_ok=not issues and not any(r['issues'] for r in rows),issues=issues,
                dependencies=dict(kit_manifest_sha256=MANIFEST,receipt_helpers=['pg1_handoff/vlm.py:candidates','select_qwen.py:prepare']),
                exact_replays=sum(r['exact_replay'] for r in rows),matched_starts=matched,by_actor_color=counts,paired=paired,B_stages=stages,rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','kit','sim'): p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args(); report=audit(**vars(args)); out=args.run/'audit100.json'
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(f"{out}: integrity_ok={report['integrity_ok']}, exact_replays={report['exact_replays']}/100, paired={report['paired']}")
    return int(not report['integrity_ok'])


if __name__=='__main__': sys.exit(main())
