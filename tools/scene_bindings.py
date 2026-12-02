"""Read-only check of the simulator names needed by the first packing task."""
from pathlib import Path
import argparse
import json

import mujoco as mj


def bindings(model):
    def named(category, name):
        obj = getattr(model, category)(name)
        return int(obj.id)

    side_map = {}
    for side in ('left', 'right'):
        arm = [named('actuator', f'openarm_{side}_joint{i}') for i in range(1, 8)]
        hand = [named('actuator', f'{side}_{digit}') for digit in
                ('index_q1', 'middle_q1', 'ring_q1', 'pinky_q1', 'thumb_q1', 'thumb_q2')]
        side_map[side] = {'arm_actuators': arm, 'hand_actuators': hand,
                          'palm_site': named('site', f'{side}_palm')}
    fixture = [named('actuator', x) for x in ('head_pan', 'head_tilt', 'desk_height')]
    all_ids = fixture + [x for side in side_map.values() for key in ('arm_actuators', 'hand_actuators') for x in side[key]]
    if len(set(all_ids)) != 29 or set(all_ids) != set(range(model.nu)):
        raise ValueError('unexpected or missing rig actuators')
    for body_name in ('carton', 'item_box'):
        body = model.body(body_name)
        if body.jntnum != 1 or model.jnt_type[body.jntadr[0]] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError(f'{body_name} needs a single free joint')
    return {'stage': 'binding preflight only', 'camera': named('camera', 'd455'),
            'carton': named('body', 'carton'), 'designated_item': named('body', 'item_box'),
            'arms': side_map, 'fixture_actuators': fixture}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, default=Path.home() / '.local/share/openarm-discovery-private/openarm-sim/mjcf/scene.xml')
    args = parser.parse_args()
    print(json.dumps(bindings(mj.MjModel.from_xml_path(str(args.scene))), indent=2))
