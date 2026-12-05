"""Grasp candidate geometry and plugin flags."""

import numpy as np

from src.common.contracts import PerceptionOutput
from src.common.registry import load_builtin_plugins, get_plugin, assert_mesh_compatible, ConfigMismatchError
from src.grasp.hand import valid_hand, valid_se3
from src.grasp.obb_presets import OBBPresets
from src.grasp.graspqp_backend import pack_object_grasp
import pytest


def _perception():
    return PerceptionOutput(
        points_world=np.array([[0.1, -0.15, 1.08], [0.14, -0.12, 1.10], [0.12, -0.18, 1.09]]),
        centroid=np.array([0.12, -0.15, 1.09]),
        obb_extents=np.array([0.08, 0.06, 0.04]),
        obb_R=np.eye(3),
        obb_center=np.array([0.12, -0.15, 1.09]),
        prompt="blue box",
        confidence=1.0,
    )


def test_obb_candidates_and_flags():
    load_builtin_plugins(include_gpu=True)
    cands = OBBPresets().generate(_perception(), "right", num_candidates=12)
    assert len(cands) >= 3
    for cand in cands:
        assert valid_se3(cand.T_world_wrist)
        assert valid_hand(cand.q_hand_pregrasp)
        assert valid_hand(cand.q_hand_grasp)
        assert cand.q_hand_grasp.shape == (6,)
        assert cand.arm_side == "right"
    assert get_plugin("grasp", "obb_presets").requires_mesh is False
    assert get_plugin("grasp", "graspqp").requires_mesh is True
    with pytest.raises(ConfigMismatchError):
        assert_mesh_compatible(get_plugin("perception", "open3d_cluster")(), get_plugin("grasp", "graspqp")())


def test_graspqp_object_frame_multiply():
    T_obj = np.eye(4)
    T_obj[:3, 3] = [0.1, 0.0, 0.05]
    T_world = np.eye(4)
    T_world[:3, 3] = [0.2, -0.1, 1.1]
    cand = pack_object_grasp(T_obj, np.zeros(6), np.array([0.4, 0.4, 0.3, 0.2, -0.4, 0.5]), 0.5, "left", T_world)
    assert np.allclose(cand.T_world_wrist[:3, 3], [0.3, -0.1, 1.15])
    assert valid_hand(cand.q_hand_grasp)
