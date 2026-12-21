"""Pure Python reference calculations for the LIBERO execution study.

Positions are measured end-effector translations (metres), sampled on
the simulation clock. Do not feed commanded increments into jerk_rms.
"""
from math import ceil, comb, isfinite, sqrt


def wait_ticks(elapsed_ms, tick_ms=50):
    """Release an action chunk after whole physics ticks, never early."""
    if not isfinite(elapsed_ms) or elapsed_ms < 0 or not isfinite(tick_ms) or tick_ms <= 0:
        raise ValueError("expected a non-negative latency and a positive time step")
    return max(1, ceil(elapsed_ms / tick_ms))


def jerk_rms(xyz, dt=0.05):
    """RMS of the Euclidean norm of the third finite difference, in m/s^3."""
    if len(xyz) < 4 or not isfinite(dt) or dt <= 0:
        raise ValueError("need at least four positions with a positive time step")
    if any(len(p) != 3 or not all(map(isfinite, p)) for p in xyz):
        raise ValueError("positions must be finite XYZ triples")
    total = 0.0
    for i in range(len(xyz) - 3):
        for j in range(3):
            d = (xyz[i+3][j] - 3*xyz[i+2][j] + 3*xyz[i+1][j] - xyz[i][j])
            total += (d / dt**3)**2
    return sqrt(total / (len(xyz) - 3))


def matched_jerks(trajectories, dt=0.05):
    """Trim the five runs at a single matched start to equal physical duration."""
    if len(trajectories) != 5:
        raise ValueError("expected all five conditions for a single initial state")
    n = min(len(traj) for traj in trajectories.values())
    return {key: jerk_rms(traj[:n], dt) for key, traj in trajectories.items()}


def mcnemar_exact(a, b):
    """Two-sided exact McNemar p value from discordant pairs."""
    if not all(isinstance(x, int) and x >= 0 for x in (a, b)):
        raise ValueError("discordant pair counts must be non-negative integers")
    n = a + b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / (2**n))


def holm(pvalues):
    """Holm adjusted p values, returned in input order."""
    adjusted = [0.0] * len(pvalues)
    prev = 0.0
    for rank, i in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        if not 0 <= pvalues[i] <= 1:
            raise ValueError("p outside [0, 1]")
        prev = min(1.0, max(prev, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = prev
    return adjusted
