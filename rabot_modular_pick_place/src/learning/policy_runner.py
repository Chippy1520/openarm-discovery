"""Policy rollout with BiD chunks and DAgger takeover.

Training itself runs in the Colab notebook. This runner does not invent
success rates. A missing policy raises.
"""

from __future__ import annotations

from src.learning.bid_decoder import BiDDecoder
from src.learning.dagger_monitor import DaggerMonitor


class PolicyRunner:
    def __init__(self, env, expert, decoder: BiDDecoder | None = None, monitor: DaggerMonitor | None = None):
        self.env = env
        self.expert = expert
        self.decoder = decoder or BiDDecoder()
        self.monitor = monitor or DaggerMonitor()

    def rollout(self, weak_policy, strong_policy, subtask, max_steps: int = 200):
        if weak_policy is None or strong_policy is None:
            raise RuntimeError("ACT/Diffusion checkpoints are not loaded. Train them in 03_train_policy_dagger_bid.ipynb.")
        self.monitor.reset()
        obs = self.env.get_observation(render=True)
        history = [obs]
        prev = None
        recoveries = []
        for step in range(max_steps):
            chunk = self.decoder.select_action_chunk(history, weak_policy, strong_policy, prev)
            trigger = self.monitor.update(
                palm=self.env.site_pos("right_palm"),
                min_distance_m=1.0,
                stage="policy",
                fsr_max=float(self.env.tactile().max()),
                fsr_required=False,
                chunk_variance=float(np_var(chunk)),
            )
            if trigger:
                report = self.expert.tree.run(subtask)
                recoveries.append((trigger, report))
                return {"trigger": trigger, "report": report, "steps": step, "recoveries": recoveries}
            action = chunk[0] if chunk.ndim == 2 else chunk
            obs = self.env.step(action, n_control=1)
            history.append(obs)
            prev = chunk
        return {"trigger": None, "steps": max_steps, "recoveries": recoveries}


def np_var(chunk) -> float:
    import numpy as np

    return float(np.var(chunk))
