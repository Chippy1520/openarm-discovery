"""Create procedural probes, run a color baseline, and review model JSONL offline."""
import argparse
from base64 import b64encode
from collections import Counter, defaultdict
import hashlib
from html import escape
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from vlm.smoke import assess, decode_point


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(path):
    manifest = json.loads(path.read_text())
    if manifest['suite'] not in {'procedural', 'approved_public', 'private_local'}:
        raise ValueError('unknown suite')
    root = path.parent.resolve()
    cases = {}
    for row in manifest['cases']:
        image = (root / row['image']).resolve()
        if not image.is_relative_to(root) or sha(image) != row['sha256']:
            raise ValueError(f'image path or digest mismatch for {row["id"]}')
        if row['id'] in cases:
            raise ValueError(f'duplicate case {row["id"]}')
        with Image.open(image) as im:
            if im.size != (row['width'], row['height']):
                raise ValueError(f'image dimensions changed for {row["id"]}')
        box = row['box']
        mask = None
        if row.get('mask') is not None:
            mask_path = (root / row['mask']).resolve()
            if not mask_path.is_relative_to(root) or sha(mask_path) != row['mask_sha256'] or box is not None:
                raise ValueError(f'invalid or ambiguous mask for {row["id"]}')
            with Image.open(mask_path) as im:
                if im.size != (row['width'], row['height']):
                    raise ValueError(f'mask dimensions changed for {row["id"]}')
                mask = im.convert('L')
            if mask.getbbox() is None:
                raise ValueError(f'empty target mask for {row["id"]}')
        if box is not None and not (0 <= box[0] <= box[2] < row['width'] and 0 <= box[1] <= box[3] < row['height']):
            raise ValueError(f'invalid box for {row["id"]}')
        if (mask is None and box is None) != (row['condition'] == 'absent'):
            raise ValueError(f'annotation does not match condition for {row["id"]}')
        cases[row['id']] = (row, image, mask)
    if not cases:
        raise ValueError('no cases')
    return manifest['suite'], cases


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    plan = json.loads(Path(__file__).with_name('plan.json').read_text())
    cases = []
    for i, box in enumerate(((12, 22, 44, 54), (73, 35, 101, 63)), 1):
        im = Image.new('RGB', (120, 84), (210, 210, 210))
        d = ImageDraw.Draw(im)
        d.rectangle(box, fill=(190, 40, 35))
        d.ellipse((51, 4, 70, 23), fill=(35, 95, 180))
        for condition, probe in [('clean', im), ('blur', im.filter(ImageFilter.GaussianBlur(4))),
                                 ('low_light', ImageEnhance.Brightness(im).enhance(0.28)), ('absent', im)]:
            ident = f'shape-{i}-{condition}'
            target = 'green triangle' if condition == 'absent' else 'red square'
            dest = root / f'{ident}.png'
            probe.save(dest)
            cases.append(dict(id=ident, base_id=f'shape-{i}', condition=condition, target=target,
                              prompt=plan['prompt'].replace('{target}', target), image=dest.name,
                              sha256=sha(dest), width=120, height=84,
                              box=None if condition == 'absent' else box))
    (root / 'manifest.json').write_text(json.dumps({'schema_version': 1, 'suite': 'procedural',
        'blur_radius': 4, 'brightness_factor': 0.28, 'cases': cases}, indent=2) + '\n')


def baseline(manifest, out):
    suite, cases = load_cases(manifest)
    if suite != 'procedural':
        raise ValueError('color baseline is defined only for the procedural suite')
    with out.open('x') as f:
        for ident, (case, path, _) in cases.items():
            t = perf_counter()
            green = case['target'] == 'green triangle'
            with Image.open(path) as im:
                pts = [divmod(i, im.width)[::-1] for i, (r, g, b) in enumerate(im.convert('RGB').getdata())
                       if ((g > max(r, b) * 1.7) if green else (r > max(g, b) * 1.7))]
            point = None if not pts else [sum(p[j] for p in pts) / len(pts) / (case[key] - 1)
                                          for j, key in enumerate(('width', 'height'))]
            f.write(json.dumps(dict(case_id=ident, model='color-centroid-baseline', revision='v1',
                                    manifest_sha256=sha(manifest), latency_ms=round((perf_counter()-t)*1000, 2),
                                    raw=json.dumps(dict(valid=point is not None, point=point)))) + '\n')


def review(manifest, inputs, out):
    suite, cases = load_cases(manifest)
    digest = sha(manifest)
    models = {}
    for path in inputs:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ident = r['case_id']
            model = (r['model'], r['revision'])
            rows = models.setdefault(model, {})
            if r['manifest_sha256'] != digest or ident not in cases or ident in rows:
                raise ValueError(f'unknown/duplicate case or mismatched manifest: {model} {ident}')
            rows[ident] = r
    if not models:
        raise ValueError('no submitted response rows')
    out.mkdir(parents=True, exist_ok=False)
    scored, cards, counts = [], defaultdict(list), Counter()
    for model, rows in models.items():
        for ident, (case, image, mask) in cases.items():
            r = rows.get(ident)
            w, h = case['width'], case['height']
            box = case['box']
            if r is None:
                status, pixel = 'missing', None
            elif r.get('error'):
                status, pixel = 'runtime_error', None
            elif not isinstance(r.get('raw'), str):
                status, pixel = 'parser_failure', None
            elif mask is not None:
                try:
                    pixel = decode_point(r['raw'], w, h)
                    status = 'present_abstention' if pixel is None else ('hit' if mask.getpixel(pixel) else 'miss')
                except ValueError:
                    status, pixel = 'parser_failure', None
            else:
                status, pixel = assess(r['raw'], w, h, box)
            kind = 'mask' if mask is not None else ('box' if box is not None else 'absent')
            counts[(*model, case['condition'], kind, status)] += 1
            item = dict(case_id=ident, target=case['target'], condition=case['condition'], annotation=kind,
                        model=model[0], revision=model[1], status=status, pixel=pixel,
                        latency_ms=r.get('latency_ms') if r else None,
                        raw=r.get('raw') if r else None, error=r.get('error') if r else None)
            scored.append(item)
            with Image.open(image) as im:
                overlay = im.convert('RGB')
                if mask is not None:
                    visible_mask = mask.point(lambda p: 90 if p else 0)
                    overlay.paste((53, 240, 153), (0, 0, w, h), visible_mask)
                draw = ImageDraw.Draw(overlay)
                if box is not None:
                    draw.rectangle(box, outline='#35f099', width=2)
                if pixel is not None:
                    x, y = pixel
                    draw.ellipse((x-3, y-3, x+3, y+3), fill='#ffff00', outline='#000000')
                pic = f'probe-{len(scored):04}.png'
                overlay.save(out / pic)
            encoded = b64encode((out / pic).read_bytes()).decode('ascii')
            cards[ident].append(f'<article><b>{escape(model[0])} · {escape(model[1])}</b>'
                                f'<img src="data:image/png;base64,{encoded}" alt="annotated probe">'
                                f'<p>{status} · {escape(str(item["latency_ms"]))} ms</p>'
                                f'<pre>{escape(str(item["raw"] if item["raw"] is not None else item["error"]))}</pre></article>')
    with (out / 'scored.jsonl').open('w') as f:
        for row in scored:
            f.write(json.dumps(row) + '\n')
    summary = [dict(model=m, revision=r, condition=c, annotation=a, status=s, count=n)
               for (m, r, c, a, s), n in sorted(counts.items())]
    (out / 'counts.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>OpenArm VLM review</title>'
        '<style>body{background:#141818;color:#e5eeee;font:16px system-ui;margin:2rem}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:1rem}article{background:#222a2a;padding:1rem;border-radius:8px}img{display:block;width:100%;max-height:260px;object-fit:contain;margin-top:.75rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
        f'<h1>OpenArm VLM review · {escape(suite)}</h1><p>Green: annotation. Yellow: prediction. No aggregate ranking.</p>'
        + ''.join(f'<h2>{escape(ident)} · {escape(cases[ident][0]["target"])}</h2><section>'
                  + ''.join(probes) + '</section>' for ident, probes in cards.items()), encoding='utf-8')
    print(f'{suite}: {len(cases)} probes × {len(models)} submitted runs; {len(scored)} scored rows → {out / "index.html"}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('prepare').add_argument('root', type=Path)
    b = sub.add_parser('baseline')
    b.add_argument('manifest', type=Path)
    b.add_argument('out', type=Path)
    r = sub.add_parser('review')
    r.add_argument('manifest', type=Path)
    r.add_argument('out', type=Path)
    r.add_argument('responses', type=Path, nargs='+')
    a = p.parse_args()
    if a.cmd == 'prepare':
        prepare(a.root)
    elif a.cmd == 'baseline':
        baseline(a.manifest, a.out)
    else:
        review(a.manifest, a.responses, a.out)


if __name__ == '__main__':
    main()
