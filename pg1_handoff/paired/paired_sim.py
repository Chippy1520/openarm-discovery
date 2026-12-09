"""Verify and run the owner-supplied paired PG1 simulation outside this checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MANIFEST_SHA256 = '01ad1e5f57e567facf474d68be87bc887f35039013ffa15b49cd0e7ac949a85c'


def outside_checkout(path):
    path = path.expanduser().resolve()
    if path.is_relative_to(REPO):
        raise ValueError('Private inputs and outputs must be outside this checkout')
    return path


def checked(data, digest, label):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Digest mismatch: {label}')
    return data


def materialize(archive, dest):
    """Copy only pinned runtime members to a new private temporary directory."""
    with zipfile.ZipFile(archive) as z:
        def member(name):
            key = 'runtime/' + name
            if z.namelist().count(key) != 1:
                raise ValueError(f'Missing or ambiguous kit member: {name}')
            return z.read(key)

        manifest = checked(member('manifest.json'), MANIFEST_SHA256, 'runtime manifest')
        for name, digest in json.loads(manifest).items():
            path = dest / name  # names come only from the pinned manifest
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(checked(member(name), digest, name))
        (dest / 'manifest.json').write_bytes(manifest)


def verify_native(kit, sim):
    locks = json.loads((kit / 'native.json').read_bytes())
    for name, digest in locks.items():
        folder = sim.parent / 'rig' / 'local' if name.endswith('.xml') else sim
        checked((folder / name).read_bytes(), digest, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('verify', 'smoke', 'run'))
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--sim', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='New private directory for a full run only')
    args = parser.parse_args()
    if (args.mode == 'run') != (args.output is not None):
        parser.error('--output is required for run and forbidden otherwise')
    archive, sim = map(outside_checkout, (args.archive, args.sim))
    output = outside_checkout(args.output) if args.output else None
    os.umask(0o077)
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        kit = Path(tmp)
        materialize(archive, kit)
        verify_native(kit, sim)
        if args.mode == 'verify':
            print('Runtime and native manifest checks passed.')
        elif args.mode == 'smoke':
            env = dict(os.environ, MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
                       LIBGL_ALWAYS_SOFTWARE='1', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
            for actor in ('A7a', 'B7a'):
                subprocess.run([sys.executable, '-IB', HERE / 'smoke_actor.py', kit, sim, actor],
                               cwd=kit, env=env, check=True)
        elif output is not None:
            subprocess.run([sys.executable, '-IB', kit / 'run_live.py', '--sim', sim,
                            '--run', output], cwd=kit, check=True)


if __name__ == '__main__':
    main()
