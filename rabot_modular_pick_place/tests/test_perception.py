"""Perception bounds and mesh validity. No GPU weights required."""

import numpy as np

from src.common.contracts import RGBDFrame
from src.perception.geometry import clamp_below_desk, crop_above_desk, normalize_unit_sphere, denormalize_unit_sphere
from src.perception.sam2_adapointr import finish_adapointr_output, prepare_adapointr_input
from src.perception.sam2_adapointr_poisson import orient_and_poisson
from src.perception.sam2_triposr_icp import scale_mesh_to_cloud
from src.common.registry import load_builtin_plugins, get_plugin


def test_desk_crop_and_clamp():
    pts = np.array([[0.2, 0.0, 0.9], [0.2, 0.0, 1.06], [0.2, 0.0, 1.2]])
    cropped = crop_above_desk(pts, 1.05)
    assert len(cropped) == 2
    assert np.all(cropped[:, 2] >= 1.05)
    clamped = clamp_below_desk(pts, 1.05)
    assert np.all(clamped[:, 2] >= 1.05)


def test_adapointr_roundtrip_and_clamp():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(300, 3)) * 0.04 + np.array([0.2, -0.1, 1.12])
    pts = np.vstack([pts, [[0.2, -0.1, 0.8]]])
    norm, mu, radius = prepare_adapointr_input(pts, desk_z=1.05, n=2048)
    assert norm.shape == (2048, 3)
    assert np.max(np.linalg.norm(norm, axis=1)) <= 1.0 + 1e-6
    restored = denormalize_unit_sphere(norm, mu, radius)
    finished = finish_adapointr_output(norm, mu, radius, desk_z=1.05)
    assert np.all(finished[:, 2] >= 1.05)
    assert len(restored) == 2048


def test_mesh_nonempty_and_flags():
    load_builtin_plugins(include_gpu=True)
    cloud = np.array(
        [
            [0.1, 0.1, 1.08],
            [0.14, 0.1, 1.08],
            [0.1, 0.14, 1.08],
            [0.12, 0.12, 1.12],
            [0.11, 0.11, 1.10],
            [0.13, 0.09, 1.09],
        ]
    )
    verts, faces, water = orient_and_poisson(cloud)
    assert len(verts) > 0 and len(faces) > 0
    assert water
    scaled = scale_mesh_to_cloud(verts, cloud)
    assert len(scaled) == len(verts)
    assert get_plugin("perception", "sam2_adapointr").outputs_mesh is False
    assert get_plugin("perception", "sam2_adapointr_poisson").outputs_mesh is True
    assert get_plugin("perception", "sam2_triposr_icp").outputs_mesh is True
    assert get_plugin("grasp", "graspqp").requires_mesh is True
    assert get_plugin("grasp", "dro_grasp").requires_mesh is False
