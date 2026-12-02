"""Install the exact supplied rig privately and run a bounded MuJoCo smoke test."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import stat
import tempfile
import zipfile

EXPECTED = '9cca7dc009fd080e4723b2758c063ca18eaa46371a5d02112bc6f28a1d640bd6'


def install(parts, root):
    if root == Path(__file__).resolve().parents[1] or root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('Keep rig outside the source checkout')
    if [p.suffix for p in parts] != [f'.part{i}' for i in range(4)]:
        raise ValueError('provide part0, part1, part2, part3 in order')
    blob = b''.join(p.read_bytes() for p in parts)
    digest = hashlib.sha256(blob).hexdigest()
    if digest != EXPECTED:
        raise ValueError(f'Unexpected archive digest: {digest}')
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_mode & 0o077:
        raise ValueError('private root must be owner-only (chmod 700)')
    target = root / 'openarm-sim'
    if target.exists():
        raise FileExistsError('Existing rig left untouched; use --smoke-only to validate it')
    with zipfile.ZipFile(io.BytesIO(blob)) as z, tempfile.TemporaryDirectory(dir=root) as staging:
        for member in z.infolist():
            name = PurePosixPath(member.filename)
            if not name.parts or name.parts[0] != 'openarm-sim' or '..' in name.parts or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f'Invalid archive member: {member.filename}')
        if z.testzip() is not None:
            raise ValueError('Corrupt ZIP member')
        z.extractall(staging)
        (Path(staging) / 'openarm-sim').rename(target)
    (root / 'archive.sha256').write_text(f'{digest}\n')


def smoke(root):
    import mujoco as mj
    import numpy as np
    from PIL import Image

    scene = root / 'openarm-sim/mjcf/scene.xml'
    model = mj.MjModel.from_xml_path(str(scene))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert model.nu == 29 and model.ncam == 4
    data.ctrl[:] = data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]]
    mj.mj_step(model, data, nstep=50)
    assert np.isfinite(data.qpos).all() and data.time > 0
    with mj.Renderer(model, height=240, width=320) as renderer:
        renderer.update_scene(data, camera='d455')
        rgb = renderer.render()
    assert rgb.shape == (240, 320, 3) and int(rgb.max()) > int(rgb.min())
    out = root / 'receipts'
    out.mkdir(exist_ok=True)
    Image.fromarray(rgb).save(out / 'd455-smoke.png')
    receipt = {'stage': 'load/hold/render', 'mujoco': mj.__version__, 'actuators': model.nu,
               'cameras': model.ncam, 'simulation_seconds': data.time, 'render_shape': list(rgb.shape),
               'pixel_range': [int(rgb.min()), int(rgb.max())], 'grasp_verified': False}
    (out / 'smoke.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path.home() / '.local/share/openarm-discovery-private')
    ap.add_argument('--smoke-only', action='store_true')
    ap.add_argument('parts', type=Path, nargs='*')
    args = ap.parse_args()
    if not args.smoke_only:
        install(args.parts, args.root.resolve())
    smoke(args.root.resolve())
