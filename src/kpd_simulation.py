"""
kpd_simulation.py - Monte Carlo evaluation of matching policies over two match runs (a stochastic extension).

A "world" is one draw of the true crossmatch result of every possible donor-patient pairing
(arc passes with its success probability, independently). A policy never sees the world directly:

  run 1  it plans cycles on the full pool; the crossmatches of the planned arcs are performed;
         a cycle is transplanted only if every one of its crossmatches is negative (passes)
  run 2  the pairs that were not transplanted stay in the pool. What was learned is kept:
         an arc that passed its crossmatch is now certain (probability 1), an arc that failed
         is removed, untested arcs keep their prior probability. The same policy re-plans.

Canadian Blood Services runs its match cycle three times a year, so two runs is roughly
eight months of the program with no new arrivals (a deliberate simplification).
Using the same worlds for every policy (common random numbers) makes the comparison sharp.
The perfect-information bound re-plans run 1 as if every crossmatch result were known.
"""
from __future__ import annotations

import numpy as np

from kpd_core import CyclePool, pool_from


def draw_world(n: int, seed: int) -> np.ndarray:
    """U[d, r] ~ Uniform(0, 1). Arc d -> r passes its crossmatch in this world iff U[d, r] < P[d, r]."""
    return np.random.default_rng(seed).random((n, n))


def _cycle_arcs(c):
    return [(c[t], c[(t + 1) % len(c)]) for t in range(len(c))]


def execute(pool: CyclePool, x: np.ndarray, passes) -> tuple[list, list]:
    """Carry out a plan. passes(d, r) -> bool. Returns (transplanted pairs, tested arcs as (d, r, passed))."""
    done, tested = [], []
    for k in np.flatnonzero(x == 1):
        c = pool.members[k]
        ok = True
        for d, r in _cycle_arcs(c):
            p = bool(passes(d, r))
            tested.append((d, r, p))
            ok &= p
        if ok:
            done.extend(c)
    return done, tested


def two_runs(pool: CyclePool, policy, U: np.ndarray, x_run1: np.ndarray | None = None) -> dict:
    """Outcome of a policy over two match runs in world U. policy(pool) -> 0/1 plan."""
    df, n = pool.df, pool.n
    P = pool.P
    x1 = policy(pool) if x_run1 is None else x_run1
    done1, tested = execute(pool, x1, lambda d, r: U[d, r] < P[d, r])
    # what the program has learned
    arcs = pool.arcs.copy()
    key = arcs["donor_pair"].to_numpy() * n + arcs["patient_pair"].to_numpy()
    known = {d * n + r: ok for d, r, ok in tested}
    newp = arcs["p_success"].to_numpy().copy()
    for i, k in enumerate(key):
        if k in known:
            newp[i] = 1.0 if known[k] else 0.0
    arcs["p_success"] = newp
    remaining = np.setdiff1d(np.arange(n), done1)
    pool2 = pool_from(df, arcs, remaining, pool.quality_bonus)
    x2 = policy(pool2)
    orig = remaining                                     # pool2 index -> original pair index
    # a run-2 arc passes if it was tested and passed, or (untested) if the world says so
    done2_local, _ = execute(pool2, x2, lambda d, r: (known.get(orig[d] * n + orig[r], None)
                                                        if (orig[d] * n + orig[r]) in known
                                                        else U[orig[d], orig[r]] < P[orig[d], orig[r]]))
    done2 = [int(orig[i]) for i in done2_local]
    high = df["high_pra"].to_numpy(); urg = df["urgent"].to_numpy()
    out = {}
    for tag, done in (("run1", done1), ("run2", done2), ("total", done1 + done2)):
        d = np.array(done, dtype=int)
        out[f"{tag}_tx"] = int(len(d))
        out[f"{tag}_high_pra"] = int(high[d].sum()) if len(d) else 0
        out[f"{tag}_urgent"] = int(urg[d].sum()) if len(d) else 0
    return out


def perfect_information(pool: CyclePool, U: np.ndarray, solve_fn) -> dict:
    """Most transplants if every crossmatch result were known before planning (one run)."""
    ok_arc = U < pool.P
    good = np.ones(pool.m, dtype=bool)
    for off, C in ((0, pool.C2), (len(pool.C2), pool.C3)):
        k = C.shape[1]
        g = np.ones(len(C), dtype=bool)
        for t in range(k):
            g &= ok_arc[C[:, t], C[:, (t + 1) % k]]
        good[off:off + len(C)] = g
    cols = np.flatnonzero(good)
    if len(cols) == 0:
        return {"tx": 0, "high_pra": 0, "urgent": 0}
    x = solve_fn(pool, pool.size.astype(float) + 1e-4 * pool.quality_sum / 150.0, columns=cols)[0]
    d = np.array([p for k in np.flatnonzero(x == 1) for p in pool.members[k]], dtype=int)
    df = pool.df
    return {"tx": int(len(d)), "high_pra": int(df["high_pra"].to_numpy()[d].sum()),
            "urgent": int(df["urgent"].to_numpy()[d].sum())}
