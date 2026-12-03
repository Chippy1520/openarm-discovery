"""Swap tests. They do not load the rig or a model."""

import unittest

import numpy as np

from pack.controller import JointController, SplitController
from pack.interfaces import Action, Observation, Selection, Selector
from pack.selectors import ColorSelector, OracleSelector


class _Hold(Selector):
    name = "hold"
    uses_privileged = False

    def select(self, obs, request):
        return Selection(request, "cube", (1, 2), self.name, False)


class _Script:
    name = "script"
    uses_privileged = True
    seen = None

    def reset(self, task, selection):
        self.done_flag = False
        self.seen = selection

    def act(self, obs, selection):
        self.done_flag = True
        if obs.privileged is None:
            raise AssertionError("scripted policy was stripped of privileged state")
        return Action(np.zeros(16), "hold")

    def done(self):
        return self.done_flag


class _Vla:
    name = "fake-vla"
    uses_privileged = False

    def reset(self, task, request):
        self.request = request
        self.done_flag = False

    def act(self, obs, request):
        self.done_flag = True
        if obs.privileged is not None:
            raise AssertionError("VLA received privileged state")
        return Action(np.ones(16), "vla")

    def done(self):
        return self.done_flag


class SwapTests(unittest.TestCase):
    def test_color_selector_names_a_blue_cube(self):
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        image[10:25, 12:28] = (40, 90, 160)
        selection = ColorSelector().select(Observation(image, np.zeros(14)), "pack the cube")
        self.assertEqual(selection.target_id, "cube")
        self.assertFalse(selection.privileged)

    def test_color_selector_abstains_when_the_cube_is_absent(self):
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        selection = ColorSelector().select(Observation(image, np.zeros(14)), "pack the cube")
        self.assertIsNone(selection.target_id)

    def test_selector_can_be_swapped_without_changing_the_policy(self):
        policy = _Script()
        controller = SplitController(OracleSelector(), policy)
        controller.reset({}, "pack the cylinder")
        controller.step(Observation(None, np.zeros(14), {"poses": {}}))
        self.assertEqual(policy.seen.target_id, "cylinder")
        other = _Script()
        swapped = SplitController(ColorSelector(), other)
        image = np.zeros((30, 30, 3), dtype=np.uint8)
        image[:, :] = (170, 50, 40)
        swapped.reset({}, "pack the cylinder")
        swapped.step(Observation(image, np.zeros(14), {"poses": {}}))
        self.assertEqual(other.seen.target_id, "cylinder")
        self.assertEqual(other.seen.source, "color")

    def test_vla_replaces_both_and_gets_no_privileged_state(self):
        controller = JointController(_Vla())
        controller.reset({}, "pack the cube")
        action = controller.step(Observation(np.zeros((2, 2, 3), dtype=np.uint8), np.zeros(14), {"secret": 1}))
        self.assertEqual(action.phase, "vla")
        self.assertEqual(action.values.shape, (16,))

    def test_step_before_reset_is_rejected(self):
        controller = JointController(_Vla())
        with self.assertRaises(RuntimeError):
            controller.step(Observation(None, np.zeros(14)))


if __name__ == "__main__":
    unittest.main()
