"""Repeat the 100-trial bank or independently replay an existing private run."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paired_sim import materialize, outside_checkout, verify_native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'audit'))
    for name in ('archive', 'sim', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    archive, sim, out = map(outside_checkout, (args.archive, args.sim, args.output))
    os.umask(0o077)
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        kit = Path(tmp)
        materialize(archive, kit)
        verify_native(kit, sim)
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   LP_NUM_THREADS='1', MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
                   LIBGL_ALWAYS_SOFTWARE='1', CUDA_VISIBLE_DEVICES='')
        if args.mode == 'run':
            out.mkdir(parents=True, exist_ok=False)
            for sub in ('receipts', 'inputs'):
                (out/sub).mkdir()
            (out/'protocol.json').write_bytes((HERE/'results/protocol.json').read_bytes())
            sys.path.insert(0, str(kit))
            import run_live
            cpus = sorted(os.sched_getaffinity(0))
            for actor in ('A7a', 'B7a'):
                from contextlib import nullcontext
                service = run_live.server(out) if actor == 'B7a' else nullcontext()
                with service, (out/(actor+'.log')).open('x') as log:
                    subprocess.run(['taskset', '-c', str(cpus[-1]), sys.executable, '-IB', kit/'run_live.py',
                                    '--sim', sim, '--run', out, '--worker', actor], env=env, cwd=kit,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([sys.executable, '-IB', HERE/'audit100.py', '--sim', sim, '--kit', kit,
                        '--run', out], env=env, cwd=kit, check=True)


if __name__ == '__main__':
    main()
