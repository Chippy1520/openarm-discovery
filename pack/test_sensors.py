"""Depth noise stays inside the D455 bound, and the tactile scene has 60 sensors."""

import unittest

import numpy as np

from pack.d455 import apply_d455_noise
from pack.tactile import load_tactile_scene, published_site


class DepthNoise(unittest.TestCase):
    def test_noise_keeps_range_and_stays_near_the_spec(self):
        rng = np.random.default_rng(1)
        depth = np.full((40, 40), 1.2, dtype=np.float32)
        noisy = apply_d455_noise(depth, rng)
        kept = noisy[noisy > 0]
        self.assertGreater(kept.size, 1400)
        relative = np.abs(kept - 1.2) / 1.2
        self.assertLess(float(np.sqrt(np.mean(relative ** 2))), 0.02)
        self.assertTrue(np.all(np.abs(kept * 1000 - np.round(kept * 1000)) < 1e-3))


class TactileScene(unittest.TestCase):
    def test_sixty_sensors_and_a_depth_camera(self):
        model, _, names = load_tactile_scene()
        self.assertEqual(len(names), 60)
        self.assertEqual(len(set(names)), 60)
        self.assertGreaterEqual(model.camera("d455_depth").id, 0)
        self.assertAlmostEqual(float(model.cam_fovy[model.camera("d455_depth").id]), 58.0)
        pos, _, _ = published_site("right", "index", 0)
        self.assertTrue(np.allclose(model.site("right_index_fsr0").pos, pos, atol=1e-6))
