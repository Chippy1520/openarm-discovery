"""Bounded offline checks; invoked in separate interpreters by paired_sim smoke."""
from pathlib import Path
import sys


def smoke(kit, sim, actor):
    import numpy as np
    sys.path[:0] = [str(kit / actor), str(kit), str(sim)]
    import run_live
    from head import Head

    w, forbidden = run_live.world(sim)
    w.reset(0, 'red')
    h = Head(w.m, 320 if actor == 'A7a' else 640, 180 if actor == 'A7a' else 360)
    h.labels = forbidden
    try:
        rgb, depth = h.frame(w.d)
        q = w.proprio().copy()
        if actor == 'A7a':
            from controller import Controller
            from vision import Tracker
            ctl = Controller()
            fr = Tracker('red').update(rgb, depth, ctl.tick)
            command = ctl.step(q, fr)
            assert command.shape == (8,) and np.isfinite(command).all()
            w.step(command)
            modules = ('controller', 'kinematics', 'vision')
        else:
            import select_qwen
            from pg1_handoff.vlm import candidates
            from entry import Candidate
            assert Path(select_qwen.__file__).resolve() == kit / 'select_qwen.py'
            assert Path(sys.modules[candidates.__module__].__file__).resolve() == kit / 'pg1_handoff/vlm.py'
            assert len(candidates(rgb, depth, 0)) == 2
            ctl = Candidate(kit / actor / 'path-b.pt')
            assert not ctl.reset(rgb, depth, np.zeros(4), 'red')
            assert ctl.step(None, None, q) is None  # no live cue, no command
            modules = ('entry', 'policy', 'tracker', 'sense')
        assert all(Path(sys.modules[n].__file__).resolve().parent == kit / actor for n in modules)
    finally:
        h.close()
    print(f'{actor} offline smoke passed.')


if __name__ == '__main__':
    smoke(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
