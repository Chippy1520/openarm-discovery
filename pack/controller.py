"""One step API over a split stack or a joint VLA."""

from pack.interfaces import Observation


class SplitController:
    """Run one selector and one action policy. Either can be replaced alone."""

    def __init__(self, selector, policy):
        self.selector = selector
        self.policy = policy
        self.selection = None
        self.request = None

    def reset(self, task, request):
        self._task = task
        self.request = request
        self.selection = None

    def step(self, obs):
        if not isinstance(obs, Observation):
            raise TypeError("expected Observation")
        if self.request is None:
            raise RuntimeError("reset the controller before stepping")
        if self.selection is None:
            view = obs if self.selector.uses_privileged else obs.public()
            self.selection = self.selector.select(view, self.request)
            self.policy.reset(self._task, self.selection)
        view = obs if self.policy.uses_privileged else obs.public()
        return self.policy.act(view, self.selection)

    def done(self):
        return self.selection is not None and self.policy.done()


class JointController:
    """A VLA sees the image, request, and measured joints. It does not get poses."""

    def __init__(self, policy):
        if policy.uses_privileged:
            raise ValueError("a joint policy cannot require privileged simulator state")
        self.policy = policy
        self.selection = None
        self.request = None

    def reset(self, task, request):
        self.request = request
        self.policy.reset(task, request)

    def step(self, obs):
        if self.request is None:
            raise RuntimeError("reset the controller before stepping")
        return self.policy.act(obs.public(), self.request)

    def done(self):
        return self.policy.done()
