"""Replay authentic Qwen A/B/N calls on their exact pre-action survey. No network or fallback."""
import hashlib
import json
from pathlib import Path
import numpy as np

MODEL = 'Qwen3-VL-8B-Instruct'


def candidates(rgb, depth, seed):
    """Reconstruct the archived presentation order, not the selected color."""
    import cv2
    h, w = depth.shape
    blobs = [[], []]
    for lo, hi in ((0, .5), (.25, .75), (.5, 1)):
        l, r = int(lo*w), int(hi*w)
        red, green, blue = np.moveaxis(rgb[:, l:r].astype('int16'), 2, 0)
        for items, ch, other in zip(blobs, (red, blue), (blue, red)):
            mask = ((ch > 48) & (ch > other*1.52) & (ch > green*1.32) & (depth[:, l:r] > 0)).astype('uint8')
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            for j in range(1, n):
                _, _, bw, bh, area = stats[j]
                if area < 6 or bw > w*.14 or bh > h*.19:
                    continue
                yy, xx = np.where(labels == j)
                xx += l
                i = ((yy-np.median(yy))**2 + (xx-np.median(xx))**2).argmin()
                uv = np.array([(xx[i]+.5)/w, (yy[i]+.5)/h], dtype='f4')
                dup = next((k for k, (_, p) in enumerate(items) if np.linalg.norm((p-uv)*[w,h]) < max(5,bw*.7)), None)
                if dup is None:
                    items.append((area, uv))
                elif area > items[dup][0]:
                    items[dup] = (area, uv)
    if not all(blobs):
        return []
    order = sorted((max(items, key=lambda p:p[0])[1] for items in blobs), key=lambda p:p[0])
    np.random.default_rng(seed+999).shuffle(order)
    return order


def survey_cue(rgb, depth_mm, request, seed, cache):
    """[normalized u,v, optical Z meters, valid]; all zeros means abstain/missing."""
    zero = np.zeros(4, 'f4')
    if request not in ('red','blue') or rgb.shape != (360,640,3) or rgb.dtype != np.uint8 or depth_mm.shape != rgb.shape[:2] or depth_mm.dtype != np.uint16:
        raise ValueError('invalid survey or request')
    path = Path(cache)/f'{seed}-{request}.json'
    if not path.exists():
        return zero, 'no_call'
    row = json.loads(path.read_bytes())
    if (row['image_sha256'], row['model'], row['seed'], row['color']) != (hashlib.sha256(rgb.tobytes()).hexdigest(), MODEL, seed, request):
        raise ValueError('survey identity mismatch')
    raw = row['server_response']
    if not raw:
        return zero, 'no_response'
    if raw['model'] != MODEL:
        raise ValueError('model identity mismatch')
    ch = raw['choices'][0]; letter = ch['message']['content'].strip()
    if ch['finish_reason'] != 'stop' or letter not in ('A','B'):
        return zero, 'abstained'
    order = candidates(rgb, depth_mm, seed)
    if len(order) != 2:
        return zero, 'no_candidates'
    if not np.array_equal(order, row['proposals']):
        raise ValueError('cannot reproduce displayed proposals')
    u,v = order['AB'.index(letter)]
    z = depth_mm[int(v*360),int(u*640)]
    return (np.array([u,v,z*.001,1], 'f4'), 'real_qwen') if z else (zero,'invalid_depth')
