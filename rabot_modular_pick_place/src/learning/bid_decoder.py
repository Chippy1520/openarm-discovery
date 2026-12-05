"""Bidirectional decoding. Backward coherence plus forward contrast.

Score(c_i) = -λ_back ||c_i[:H_ov] - c_prev[-H_ov:]||^2
             + λ_fwd (log p_strong(c_i | o_t) - log p_weak(c_i | o_t))
"""

from __future__ import annotations

import numpy as np

from src.common.interfaces import BaseActionDecoder


def chunk_score(
    chunk: np.ndarray,
    prev_chunk: np.ndarray | None,
    logp_strong: float,
    logp_weak: float,
    lambda_back: float = 1.0,
    lambda_fwd: float = 1.0,
    overlap: int = 4,
) -> float:
    chunk = np.asarray(chunk, dtype=np.float64)
    back = 0.0
    if prev_chunk is not None:
        prev = np.asarray(prev_chunk, dtype=np.float64)
        h = min(overlap, len(chunk), len(prev))
        back = float(np.sum((chunk[:h] - prev[-h:]) ** 2))
    return -lambda_back * back + lambda_fwd * (float(logp_strong) - float(logp_weak))


class BiDDecoder(BaseActionDecoder):
    name = "bid"

    def __init__(self, n_samples: int = 16, overlap: int = 4, replan_steps: int = 4):
        self.n_samples = n_samples
        self.overlap = overlap
        self.replan_steps = replan_steps

    def select_action_chunk(self, obs_history, weak_policy, strong_policy, prev_chunk):
        samples = []
        for i in range(self.n_samples):
            chunk, logp_s = strong_policy.sample(obs_history, seed=i)
            logp_w = weak_policy.log_prob(obs_history, chunk)
            samples.append((chunk_score(chunk, prev_chunk, logp_s, logp_w, overlap=self.overlap), chunk))
        samples.sort(key=lambda item: item[0], reverse=True)
        return np.asarray(samples[0][1], dtype=np.float32)
