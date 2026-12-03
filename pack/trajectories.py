"""Joint trajectories for the brace-and-place arms.

The old glide was a smoothstep, s^2 (3 - 2s), between two joint targets.
These are the four laws used in the variant viewer.
"""

import numpy as np


def quintic(s):
    """Minimum-jerk polynomial. Zero velocity and acceleration at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return s**3 * (10.0 + s * (-15.0 + 6.0 * s))


def cosine(s):
    """Raised-cosine blend. Zero velocity at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * s)


def cubic_hermite(q0, q1, v0, v1, s, duration):
    """Cubic blend through the ends with boundary velocity, so waypoints are not stops."""
    s = np.clip(s, 0.0, 1.0)
    h00 = (2.0 * s - 3.0) * s**2 + 1.0
    h10 = (s - 2.0) * s**2
    h01 = (-2.0 * s + 3.0) * s**2
    h11 = (s - 1.0) * s**2
    return h00 * q0 + h10 * duration * v0 + h01 * q1 + h11 * duration * v1


def lq_gain(dt, q_pos=50.0, q_vel=1.5, effort=0.15):
    """Discrete LQR gain for a joint double integrator. Returns K for [q, qd]."""
    a = np.array([[1.0, dt], [0.0, 1.0]])
    b = np.array([[0.5 * dt * dt], [dt]])
    q = np.diag([q_pos, q_vel])
    r = np.array([[effort]])
    p = q.copy()
    k = np.zeros((1, 2))
    for _ in range(60):
        k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        p = q + a.T @ p @ (a - b @ k)
    return k.ravel()


def lq_step(q, qd, ref, refd, refdd, gain, dt):
    """Track a polynomial reference with the LQR acceleration law."""
    acc = refdd - gain[0] * (q - ref) - gain[1] * (qd - refd)
    qd = qd + acc * dt
    q = q + qd * dt
    return q, qd
