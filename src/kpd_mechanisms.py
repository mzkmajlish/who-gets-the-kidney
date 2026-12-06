"""
kpd_mechanisms.py - the allocation rules compared in the project, including the proposed mechanism.

Every rule returns a 0/1 plan over the candidate cycles of a CyclePool (see kpd_core.py).

Benchmarks
    naive_max_cardinality  plan as many transplants as possible, ignoring crossmatch risk
    greedy                 take the cycle with the most expected transplants, repeat
    efficiency             maximise expected transplants (optionally two-way cycles only)
    equity                 maximise expected match-quality points
    points_rule            maximise expected priority points (Canadian CBS table, US OPTN table, or ours)
    strict_priority        highly sensitised patients first, then urgent patients, then volume

Proposed mechanism: fair_share_matching (three stages)
    1. volume ceiling       E* = the most expected transplants any plan can deliver
    2. fair-share floor     theta* = the largest share theta such that BOTH priority groups
                            (highly sensitised; clinically urgent) are guaranteed at least theta of
                            the expected transplants they would get if they were the program's
                            only goal, while total expected transplants stay >= (1 - delta) x E*
    3. points               keep a fixed share (retain, 90 %) of that fair share as a floor for each
                            group, and among plans meeting the guardrail and both floors maximise
                            expected priority-and-quality points (anchored on the Canadian KPD point scale).
                            Retaining 90 % rather than 100 % leaves the room stage 3 needs: at theta*
                            itself the floors and the guardrail pin the plan down almost completely.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kpd_core import MAX_QUALITY, Constraint, CyclePool, solve

TIE = 1e-5   # tiny tie-breaker so that equally good plans are resolved the same way by any solver


# ================================================================== per-transplant point tables
@dataclass
class Weights:
    """Stage-3 points of the proposed mechanism, in 'transplant' units (CBS points / 100)."""
    sensitised: float = 1.25          # CBS: +125 on a 100-point base when cPRA >= 80
    sensitised_cpra: int = 80
    urgency: float = 0.75             # most urgent (score 5) = CBS special-priority bonus (+75), pro rata below
    wait_per_month: float = 0.01      # CBS: dialysis wait days/30 points = 1 point a month
    quality: float = 0.5              # a perfect match (quality 150) adds half a transplant

    def patient_points(self, df) -> np.ndarray:
        u = df["patient_urgency_score"].to_numpy()
        return (1.0 + self.sensitised * (df["patient_cpra_pct"].to_numpy() >= self.sensitised_cpra)
                + self.urgency * (u - 1) / 4.0 + self.wait_per_month * df["patient_waiting_months"].to_numpy())


def arc_points(pool: CyclePool, table: str, w: Weights | None = None) -> np.ndarray:
    """Points for every possible transplant (n x n: donor pair x patient pair), divided by 100.

    cbs  : Canadian Blood Services KPD match points (Malik & Cole 2014, Table 2). Items the dataset
           cannot support (paediatric, prior living donor, same city, EBV) score zero.
    optn : OPTN Policy 13.8.F KPD points (Table 13-4). Items without data score zero.
    ours : stage 3 of the proposed mechanism (Weights).
    """
    df, n = pool.df, pool.n
    cpra = df["patient_cpra_pct"].to_numpy(); wait = df["patient_waiting_months"].to_numpy()
    pbt = df["patient_blood_type"].to_numpy(); dbt = df["donor_blood_type"].to_numpy()
    page = df["patient_age"].to_numpy(); dage = df["donor_age"].to_numpy()
    V = np.zeros((n, n))
    if table == "cbs":
        V += (100 + 125 * (cpra >= 80) + wait)[None, :]                    # any transplant, cPRA >= 80, wait days/30
        V += 75 * ((dbt[:, None] == "O") & (pbt[None, :] == "O"))           # O donor to O patient
        V += 75 * (pool.M == 0)                                              # 0/6 HLA mismatch
        V += 5 * (np.abs(dage[:, None] - page[None, :]) <= 30)               # age difference <= 30 years
        V += 5 * ((dbt[:, None] == pbt[None, :]) & (pbt[None, :] != "O"))   # ABO identical (A-A, B-B, AB-AB)
        V /= 100.0
    elif table == "optn":
        bands = [(20, 0), (30, 5), (40, 10), (50, 15), (60, 20), (70, 25), (75, 50), (80, 75), (85, 125),
                 (90, 200), (95, 300), (96, 500), (97, 700), (98, 900), (99, 1250)]
        cpra_pts = np.select([cpra < b for b, _ in bands], [p for _, p in bands], 1500)
        cand_abo = np.array([{"O": 100, "B": 50, "A": 25, "AB": 0}[b] for b in pbt])
        paired_donor_abo = np.array([{"O": 0, "B": 100, "A": 250, "AB": 500}[b] for b in dbt])
        V += (100 + 0.07 * wait * 30.44 + cand_abo + paired_donor_abo + cpra_pts)[None, :]
        V += 10 * (pool.M == 0)                                              # 0-ABDR mismatch
        V /= 100.0
    elif table == "ours":
        w = w or Weights()
        V += w.patient_points(df)[None, :] + w.quality * pool.Q / MAX_QUALITY
    else:
        raise ValueError(table)
    return np.where(pool.P > 0, V, 0.0)


def cycle_points(pool: CyclePool, V: np.ndarray) -> np.ndarray:
    """Expected points of each cycle: success probability x the points of its transplants."""
    tot = np.zeros(pool.m)
    for off, C in ((0, pool.C2), (len(pool.C2), pool.C3)):
        k = C.shape[1]
        s = np.zeros(len(C))
        for t in range(k):
            s += V[C[:, t], C[:, (t + 1) % k]]
        tot[off:off + len(C)] = s
    return pool.prob * tot


# ================================================================== benchmarks
def efficiency(pool: CyclePool, two_way_only=False, **kw):
    cols = np.flatnonzero(pool.size == 2) if two_way_only else None
    return solve(pool, pool.exp_tx + TIE * pool.exp_quality / MAX_QUALITY, columns=cols, **kw)[0]


def equity(pool: CyclePool, **kw):
    return solve(pool, pool.exp_quality / MAX_QUALITY + TIE * pool.exp_tx, **kw)[0]


def naive_max_cardinality(pool: CyclePool, **kw):
    """Treats every blood-type-compatible pairing as certain: the most transplants on paper (ties -> quality)."""
    return solve(pool, pool.size + 1e-3 * pool.quality_sum / MAX_QUALITY, **kw)[0]


def greedy(pool: CyclePool):
    """Repeatedly take the remaining cycle with the most expected transplants that shares no pair."""
    used = np.zeros(pool.n, dtype=bool)
    x = np.zeros(pool.m, dtype=int)
    for k in np.argsort(-pool.exp_tx, kind="stable"):
        c = list(pool.members[k])
        if not used[c].any():
            x[k] = 1; used[c] = True
    return x


def points_rule(pool: CyclePool, table: str, w: Weights | None = None, constraints=(), **kw):
    v = cycle_points(pool, arc_points(pool, table, w))
    return solve(pool, v + TIE * pool.exp_tx, constraints=constraints, **kw)[0]


def strict_priority(pool: CyclePool, tol=1e-6, **kw):
    """Preemptive goals, solved in sequence: expected High-PRA transplants, then urgent, then total."""
    eh, eu = pool.group_exp("high_pra"), pool.group_exp("urgent")
    x1 = solve(pool, eh + TIE * pool.exp_tx, **kw)[0]
    c1 = Constraint(eh, ">=", float(eh @ x1) * (1 - tol))
    x2 = solve(pool, eu + TIE * pool.exp_tx, constraints=[c1], **kw)[0]
    c2 = Constraint(eu, ">=", float(eu @ x2) * (1 - tol))
    return solve(pool, pool.exp_tx + TIE * pool.exp_quality / MAX_QUALITY, constraints=[c1, c2], **kw)[0]


def inclusion_rule(pool: CyclePool, min_high_pra_in_plan: int, **kw):
    """Maximise expected transplants while placing at least k High-PRA patients in some exchange
    ('opportunity' fairness: counts places in the plan, not chances of a transplant)."""
    c = Constraint(pool.group_counts["high_pra"], ">=", min_high_pra_in_plan - 1e-9)
    return solve(pool, pool.exp_tx + TIE * pool.exp_quality / MAX_QUALITY, constraints=[c], **kw)[0]


# ================================================================== reference optima
def reference_optima(pool: CyclePool, **kw) -> dict:
    """E*, and the best each priority group could do if it were the program's only goal."""
    eh, eu = pool.group_exp("high_pra"), pool.group_exp("urgent")
    x_eff = efficiency(pool, **kw)
    x_h = solve(pool, eh + TIE * pool.exp_tx, **kw)[0]
    x_u = solve(pool, eu + TIE * pool.exp_tx, **kw)[0]
    return {"E_star": float(pool.exp_tx @ x_eff), "ideal_high_pra": float(eh @ x_h), "ideal_urgent": float(eu @ x_u),
            "x_eff": x_eff, "x_ideal_high_pra": x_h, "x_ideal_urgent": x_u}


# ================================================================== the proposed mechanism
def fair_share_theta(pool: CyclePool, ref: dict, delta: float, **kw) -> float:
    """Stage 2: the largest theta with E_H >= theta I_H, E_U >= theta I_U and E >= (1 - delta) E*."""
    eh, eu = pool.group_exp("high_pra"), pool.group_exp("urgent")
    cons = [Constraint(pool.exp_tx, ">=", (1 - delta) * ref["E_star"]),
            Constraint(eh, ">=", 0.0, t_coef=-ref["ideal_high_pra"]),
            Constraint(eu, ">=", 0.0, t_coef=-ref["ideal_urgent"])]
    _, theta, _, _ = solve(pool, TIE * pool.exp_tx, constraints=cons, t_objective=1.0, **kw)
    return float(theta)


def fair_share_matching(pool: CyclePool, delta: float = 0.05, retain: float = 0.9, ref: dict | None = None,
                        w: Weights | None = None, theta: float | None = None, **kw) -> dict:
    """The proposed three-stage mechanism.
    delta  : the most total volume (share of E*) the program gives up for fairness and quality
    retain : the share of the stage-2 fair share guaranteed to each priority group in stage 3
    Pass theta to skip stage 2 (for example when only the weights change)."""
    ref = ref or reference_optima(pool, **kw)
    if theta is None:
        theta = fair_share_theta(pool, ref, delta, **kw)
    eh, eu = pool.group_exp("high_pra"), pool.group_exp("urgent")
    floor_h = retain * theta * (1 - 1e-6) * ref["ideal_high_pra"]
    floor_u = retain * theta * (1 - 1e-6) * ref["ideal_urgent"]
    cons = [Constraint(pool.exp_tx, ">=", (1 - delta) * ref["E_star"] * (1 - 1e-7)),
            Constraint(eh, ">=", floor_h), Constraint(eu, ">=", floor_u)]
    x = points_rule(pool, "ours", w, constraints=cons, **kw)
    return {"x": x, "theta": theta, "delta": delta, "retain": retain, "floor_high_pra": floor_h, "floor_urgent": floor_u,
            "guardrail": (1 - delta) * ref["E_star"], "E_star": ref["E_star"],
            "ideal_high_pra": ref["ideal_high_pra"], "ideal_urgent": ref["ideal_urgent"]}


# ================================================================== frontiers (epsilon-constraint)
def max_volume_given(pool: CyclePool, coef: np.ndarray, level: float, **kw):
    """The most expected transplants subject to coef . x >= level (one point of a trade-off frontier)."""
    return solve(pool, pool.exp_tx + TIE * pool.exp_quality / MAX_QUALITY,
                 constraints=[Constraint(coef, ">=", level)], **kw)[0]
