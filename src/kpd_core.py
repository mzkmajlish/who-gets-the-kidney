"""
kpd_core.py - data, compatibility graph, exchange cycles, the cycle-selection MILP and the scorecard.

OMIS 4000 Final Project, Kidney Paired Donation (KPD) allocation.

Pipeline
    load_pairs()            read the 200 incompatible pairs from the course workbook
    build_arcs()            donor -> patient arcs: ABO feasibility, HLA mismatches, age gap,
                            match-quality score and crossmatch success probability
    CyclePool(...)          every 2-way and 3-way exchange cycle with its attributes
    solve()                 cycle-selection MILP (Gurobi if the licence allows the size, else HiGHS)
    scorecard()             expected and simulated outcomes of a plan, overall and by patient group

Conventions
    Pair k = (patient k, donor k). An arc (j -> i) means "the donor of pair j gives to the patient
    of pair i". A cycle (a, b, c) means donor a -> patient b, donor b -> patient c, donor c -> patient a,
    so every pair in the cycle both gives and receives one kidney.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "data" / "kpd_student_dataset.xlsx"

# ------------------------------------------------------------------ project parameters (project description)
HLA_LOCI = ["A1", "A2", "B1", "B2", "DR1", "DR2"]
HLA_SCORE = {0: 100, 1: 85, 2: 70, 3: 55, 4: 40, 5: 25, 6: 10}   # match score by number of HLA mismatches
MAX_QUALITY = 150.0                                               # 100 (HLA) + 50 (age), best possible pairing
TIER_FAILURE = {"Low": 0.05, "Medium": 0.45, "High": 0.90}        # indicative crossmatch-failure rates (Read Me sheet)
MAX_CYCLE = 3                                                     # two-way and three-way exchanges only

# ------------------------------------------------------------------ patient groups used for fairness
URGENT_MIN_SCORE = 4          # urgency score 4 or 5 = clinically urgent
HIGH_PRA_TIER = "High"        # cPRA 80 to 99 in this pool


# ======================================================================== data
REQUIRED = ["pair_id", "patient_id", "patient_blood_type", "patient_age", "patient_pra_tier", "patient_cpra_pct",
            "patient_waiting_months", "patient_urgency_score", "donor_id", "donor_blood_type", "donor_age",
            "donor_relationship_to_patient"] + [f"patient_HLA_{l}" for l in HLA_LOCI] + [f"donor_HLA_{l}" for l in HLA_LOCI]


def load_pairs(path: Path | str = WORKBOOK) -> pd.DataFrame:
    """Read the 'Incompatible Pairs' sheet and check it is what the model expects."""
    path = Path(path)
    df = pd.read_excel(path, sheet_name="Incompatible Pairs") if path.suffix == ".xlsx" else pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df[REQUIRED].copy()
    assert df["pair_id"].is_unique, "pair_id must be unique"
    assert df["patient_blood_type"].isin(["O", "A", "B", "AB"]).all() and df["donor_blood_type"].isin(["O", "A", "B", "AB"]).all()
    assert df["patient_pra_tier"].isin(TIER_FAILURE).all()
    assert df["patient_cpra_pct"].between(0, 99).all()
    assert df["patient_urgency_score"].between(1, 5).all()
    df = df.reset_index(drop=True)
    df["urgent"] = df["patient_urgency_score"] >= URGENT_MIN_SCORE
    df["high_pra"] = df["patient_pra_tier"] == HIGH_PRA_TIER
    return df


# ======================================================================== compatibility graph
def abo_compatible(donor: str, patient: str) -> bool:
    """O donors give to anyone, AB patients receive from anyone, otherwise blood types must match."""
    return donor == "O" or patient == "AB" or donor == patient


def age_score(gap) -> np.ndarray:
    """50 - 1.25 x |age difference| for differences up to 40 years, 0 beyond (project description)."""
    gap = np.abs(np.asarray(gap, dtype=float))
    return np.where(gap <= 40, 50.0 - 1.25 * gap, 0.0)


def crossmatch_success(cpra_pct, tier, model: str = "smooth") -> np.ndarray:
    """Probability that an ABO-compatible donor-patient pairing clears the crossmatch.

    smooth : 1 - cPRA/100. cPRA is, by definition, the share of an otherwise compatible donor pool
             the patient reacts against, so a random donor passes with probability 1 - cPRA/100.
    tier   : the indicative tier rates used to generate the data (Read Me): 95 / 55 / 10 percent.
    """
    if model == "tier":
        return np.array([1.0 - TIER_FAILURE[t] for t in np.atleast_1d(tier)])
    if model == "smooth":
        return np.clip(1.0 - np.asarray(cpra_pct, dtype=float) / 100.0, 0.01, 1.0)
    raise ValueError(model)


def build_arcs(df: pd.DataFrame, xm_model: str = "smooth") -> pd.DataFrame:
    """One row per feasible arc: the donor of pair j can give to the patient of pair i (i != j)."""
    n = len(df)
    j, i = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")          # j = donor pair, i = patient pair
    j, i = j.ravel(), i.ravel()
    keep = j != i
    dbt, pbt = df["donor_blood_type"].to_numpy(), df["patient_blood_type"].to_numpy()
    abo = (dbt[j] == "O") | (pbt[i] == "AB") | (dbt[j] == pbt[i])
    keep &= abo
    j, i = j[keep], i[keep]
    donor_hla = df[[f"donor_HLA_{l}" for l in HLA_LOCI]].to_numpy()
    patient_hla = df[[f"patient_HLA_{l}" for l in HLA_LOCI]].to_numpy()
    mism = (donor_hla[j] != patient_hla[i]).sum(axis=1)                      # loci where the alleles differ
    gap = np.abs(df["donor_age"].to_numpy()[j] - df["patient_age"].to_numpy()[i])
    q_hla = np.array([HLA_SCORE[m] for m in mism], dtype=float)
    q_age = age_score(gap)
    p = crossmatch_success(df["patient_cpra_pct"].to_numpy()[i], df["patient_pra_tier"].to_numpy()[i], xm_model)
    return pd.DataFrame({"donor_pair": j, "patient_pair": i,
                         "donor_id": df["donor_id"].to_numpy()[j], "patient_id": df["patient_id"].to_numpy()[i],
                         "hla_mismatches": mism, "age_gap": gap, "q_hla": q_hla, "q_age": q_age,
                         "quality": q_hla + q_age, "p_success": p})


# ======================================================================== cycles
def enumerate_cycles(arcs: pd.DataFrame, n: int, max_len: int = MAX_CYCLE):
    """All directed 2-cycles and 3-cycles, each listed once with its smallest pair first."""
    adj = np.zeros((n, n), dtype=bool)
    adj[arcs["donor_pair"].to_numpy(), arcs["patient_pair"].to_numpy()] = True
    c2 = [(a, b) for a in range(n) for b in np.flatnonzero(adj[a]) if b > a and adj[b, a]]
    c3 = []
    if max_len >= 3:
        for a in range(n):
            for b in np.flatnonzero(adj[a]):
                if b <= a:
                    continue
                ks = np.flatnonzero(adj[b] & adj[:, a])                        # b -> k and k -> a
                c3.extend((a, b, k) for k in ks if k > a and k != b)
    return np.array(c2, dtype=int).reshape(-1, 2), np.array(c3, dtype=int).reshape(-1, 3)


@dataclass
class CyclePool:
    """Every candidate exchange cycle with the attributes the objectives and constraints need."""
    df: pd.DataFrame
    arcs: pd.DataFrame
    C2: np.ndarray
    C3: np.ndarray
    quality_bonus: float = 0.5                      # eta: value of a perfect match relative to a transplant
    P: np.ndarray = field(init=False, repr=False)   # n x n arc success probabilities
    Q: np.ndarray = field(init=False, repr=False)   # n x n arc quality scores

    def __post_init__(self):
        n = len(self.df)
        self.n = n
        self.P = np.zeros((n, n)); self.Q = np.zeros((n, n)); self.M = np.full((n, n), -1)
        a = self.arcs
        self.P[a.donor_pair, a.patient_pair] = a.p_success
        self.Q[a.donor_pair, a.patient_pair] = a.quality
        self.M[a.donor_pair, a.patient_pair] = a.hla_mismatches
        self.members = [tuple(int(v) for v in c) for c in self.C2] + [tuple(int(v) for v in c) for c in self.C3]
        self.m = len(self.members)
        self.size = np.concatenate([np.full(len(self.C2), 2), np.full(len(self.C3), 3)])
        prob, qual = [], []
        for C in (self.C2, self.C3):
            k = C.shape[1]
            pr, q = np.ones(len(C)), np.zeros(len(C))
            for t in range(k):
                d, r = C[:, t], C[:, (t + 1) % k]                              # donor of d gives to patient of r
                pr *= self.P[d, r]; q += self.Q[d, r]
            prob.append(pr); qual.append(q)
        self.prob = np.concatenate(prob)                   # probability every crossmatch in the cycle passes
        self.quality_sum = np.concatenate(qual)            # sum of the arc quality scores in the cycle
        self.exp_tx = self.size * self.prob                # expected transplants (cycle goes ahead only if all pass)
        self.exp_quality = self.prob * self.quality_sum    # expected quality points
        self.set_quality_bonus(self.quality_bonus)
        rows = np.concatenate([self.C2.ravel(), self.C3.ravel()])
        cols = np.concatenate([np.repeat(np.arange(len(self.C2)), 2), len(self.C2) + np.repeat(np.arange(len(self.C3)), 3)])
        self.A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, self.m))   # pair-cycle incidence
        self.group_counts = {}
        for g in ["urgent", "high_pra"]:
            self.group_counts[g] = self.A.T @ self.df[g].to_numpy().astype(float)
        tiers = self.df["patient_pra_tier"].to_numpy()
        for t in ["Low", "Medium", "High"]:
            self.group_counts[f"tier_{t}"] = self.A.T @ (tiers == t).astype(float)
        self.group_counts["blood_O"] = self.A.T @ (self.df["patient_blood_type"].to_numpy() == "O").astype(float)

    def set_quality_bonus(self, eta: float):
        """Quality-adjusted expected transplants: each transplant counts 1 + eta x (quality / 150)."""
        self.quality_bonus = eta
        self.qa_tx = self.prob * (self.size + eta * self.quality_sum / MAX_QUALITY)

    def group_exp(self, group: str) -> np.ndarray:
        """Expected transplants to patients of a group, per cycle."""
        return self.prob * self.group_counts[group]

    def patient_sum(self, values: np.ndarray) -> np.ndarray:
        """Sum of a per-patient value over the patients of each cycle."""
        return self.A.T @ np.asarray(values, dtype=float)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"cycle": self.members, "size": self.size, "prob": self.prob, "exp_tx": self.exp_tx,
                             "quality_sum": self.quality_sum, "n_high_pra": self.group_counts["high_pra"],
                             "n_urgent": self.group_counts["urgent"]})


def build_pool(df: pd.DataFrame, xm_model: str = "smooth", quality_bonus: float = 0.5) -> CyclePool:
    arcs = build_arcs(df, xm_model)
    C2, C3 = enumerate_cycles(arcs, len(df))
    return CyclePool(df, arcs, C2, C3, quality_bonus)


def pool_from(df: pd.DataFrame, arcs: pd.DataFrame, keep_pairs, quality_bonus: float = 0.5) -> CyclePool:
    """A pool restricted to some pairs, reusing (possibly updated) arcs. Pair indices are renumbered 0..n-1.
    Used for the sub-pool robustness check and for the second match run of the two-round simulation."""
    keep = np.asarray(sorted(keep_pairs))
    remap = -np.ones(len(df), dtype=int)
    remap[keep] = np.arange(len(keep))
    d = df.iloc[keep].reset_index(drop=True)
    a = arcs[np.isin(arcs["donor_pair"], keep) & np.isin(arcs["patient_pair"], keep) & (arcs["p_success"] > 0)].copy()
    a["donor_pair"] = remap[a["donor_pair"].to_numpy()]
    a["patient_pair"] = remap[a["patient_pair"].to_numpy()]
    a = a.reset_index(drop=True)
    C2, C3 = enumerate_cycles(a, len(d))
    return CyclePool(d, a, C2, C3, quality_bonus)


# ======================================================================== the MILP
@dataclass
class Constraint:
    """coef . x  (+ t_coef . t)  sense  rhs, with sense one of '>=', '<='."""
    coef: np.ndarray
    sense: str
    rhs: float
    t_coef: float = 0.0


SOLVER_LOG: list = []


def solve(pool: CyclePool, objective: np.ndarray, constraints=(), columns=None, t_objective: float = 0.0,
          t_bounds=(0.0, 1.0), mip_gap: float = 1e-5, time_limit: float = 900.0, solver: str = "auto"):
    """Cycle-selection MILP.

        maximise   objective . x  +  t_objective * t
        subject to sum of x over the cycles containing pair k  <= 1   for every pair k   (each donor gives
                                                                                          and each patient
                                                                                          receives at most once)
                   extra linear constraints (Constraint objects)
                   x binary, t continuous in t_bounds (t is only used by the max-min fairness stage)

    columns restricts the candidate cycles (for example two-way cycles only).
    Returns (x as a 0/1 vector over all cycles, t, objective value, solver name).
    Uses Gurobi when available and licensed for the model size, otherwise HiGHS (exact, open source).
    """
    cols = np.arange(pool.m) if columns is None else np.asarray(columns)
    use_t = t_objective != 0.0 or any(c.t_coef != 0.0 for c in constraints)
    nx = len(cols)
    nv = nx + (1 if use_t else 0)
    # one variable vector z = [x (binary, one per candidate cycle), t (continuous, optional)]
    A = pool.A[:, cols]
    if use_t:
        A = sp.hstack([A, sp.csr_matrix((pool.n, 1))]).tocsr()
    obj = np.asarray(objective, dtype=float)[cols]
    if use_t:
        obj = np.append(obj, t_objective)
    rows, lo, hi = [], [], []
    for c in constraints:
        r = np.asarray(c.coef, dtype=float)[cols]
        rows.append(np.append(r, c.t_coef) if use_t else r)
        lo.append(c.rhs if c.sense == ">=" else -np.inf)
        hi.append(np.inf if c.sense == ">=" else c.rhs)
    G = sp.csr_matrix(np.vstack(rows)) if rows else None
    vlb = np.zeros(nv); vub = np.ones(nv)
    if use_t:
        vlb[-1], vub[-1] = t_bounds
    t0 = time.time()
    z = val = None
    used = None
    if solver in ("auto", "gurobi"):
        try:
            import gurobipy as gp
            from gurobipy import GRB
            with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as mdl:
                mdl.Params.MIPGap = mip_gap
                mdl.Params.TimeLimit = time_limit
                vtype = np.array([GRB.BINARY] * nx + ([GRB.CONTINUOUS] if use_t else []))
                zv = mdl.addMVar(nv, lb=vlb, ub=vub, vtype=vtype, name="z")
                mdl.addConstr(A @ zv <= np.ones(pool.n), name="pair_once")
                if G is not None:
                    for k in range(G.shape[0]):
                        g = G[k]
                        if np.isfinite(lo[k]):
                            mdl.addConstr(g @ zv >= np.array([lo[k]]))
                        if np.isfinite(hi[k]):
                            mdl.addConstr(g @ zv <= np.array([hi[k]]))
                mdl.setObjective(obj @ zv, GRB.MAXIMIZE)
                mdl.optimize()
                if mdl.SolCount == 0 or mdl.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
                    raise RuntimeError(f"Gurobi status {mdl.Status}")
                z, val, used = zv.X, float(mdl.ObjVal), "gurobi"
        except Exception as e:  # size-limited licence, no licence, or gurobipy not installed
            if solver == "gurobi":
                raise
            SOLVER_LOG.append(f"gurobi unavailable ({str(e).splitlines()[0][:80]}), used HiGHS")
    if z is None:
        from scipy.optimize import Bounds, LinearConstraint, milp
        cons = [LinearConstraint(A, -np.inf, 1.0)]
        if G is not None:
            cons.append(LinearConstraint(G, np.array(lo), np.array(hi)))
        integrality = np.ones(nv)
        if use_t:
            integrality[-1] = 0
        res = milp(c=-obj, constraints=cons, integrality=integrality, bounds=Bounds(vlb, vub),
                   options={"disp": False, "time_limit": time_limit, "mip_rel_gap": mip_gap})
        if res.x is None:
            raise RuntimeError(f"HiGHS: {res.message}")
        z, val, used = res.x, float(-res.fun), "highs"
    full = np.zeros(pool.m, dtype=int)
    full[cols] = np.round(z[:nx]).astype(int)
    t_sol = float(z[-1]) if use_t else None
    SOLVER_LOG.append(f"{used}: {nx:,} cycles, {len(constraints)} extra constraints, {time.time() - t0:.1f}s")
    return full, t_sol, val, used


# ======================================================================== evaluation
RNG_SEED = 4000


def check_plan(members, pool: CyclePool) -> None:
    """Refuse to score an infeasible plan: a pair in two chosen exchanges, or a pairing that is not in the graph."""
    seen = np.zeros(pool.n, dtype=int)
    for c in members:
        seen[list(c)] += 1
        k = len(c)
        if any(pool.P[c[t], c[(t + 1) % k]] <= 0 for t in range(k)):
            raise ValueError(f"infeasible plan: exchange {tuple(c)} uses a pairing that is not in the compatibility graph")
    if (seen > 1).any():
        raise ValueError(f"infeasible plan: pairs {np.flatnonzero(seen > 1).tolist()} appear in more than one exchange")


def scorecard(x: np.ndarray, pool: CyclePool, n_sim: int = 20000, seed: int = RNG_SEED) -> dict:
    """Everything we report about a plan (a 0/1 vector over the candidate cycles)."""
    df = pool.df
    sel = np.flatnonzero(x == 1)
    members = [pool.members[k] for k in sel]
    prob = pool.prob[sel]; size = pool.size[sel]
    check_plan(members, pool)
    # per-patient view: who receives a kidney, from whom, with what quality, and with what chance
    rec_prob = np.zeros(pool.n); rec_q = np.full(pool.n, np.nan); rec_mm = np.full(pool.n, np.nan)
    in_plan = np.zeros(pool.n, dtype=bool)
    for c, pr in zip(members, prob):
        k = len(c)
        for t in range(k):
            d, r = c[t], c[(t + 1) % k]
            rec_prob[r] = pr; rec_q[r] = pool.Q[d, r]; rec_mm[r] = pool.M[d, r]; in_plan[r] = True
    urgent = df["urgent"].to_numpy(); high = df["high_pra"].to_numpy(); tiers = df["patient_pra_tier"].to_numpy()
    blood_o = df["patient_blood_type"].to_numpy() == "O"
    rng = np.random.default_rng(seed)
    realised = (rng.random((n_sim, len(sel))) < prob) @ size if len(sel) else np.zeros(n_sim)
    out = {
        "cycles": int(len(sel)), "two_way": int((size == 2).sum()), "three_way": int((size == 3).sum()),
        "planned_transplants": int(in_plan.sum()),
        "exp_transplants": float(rec_prob.sum()),
        "exp_high_pra": float(rec_prob[high].sum()), "exp_urgent": float(rec_prob[urgent].sum()),
        "exp_low_tier": float(rec_prob[tiers == "Low"].sum()), "exp_medium_tier": float(rec_prob[tiers == "Medium"].sum()),
        "exp_blood_O": float(rec_prob[blood_o].sum()), "exp_non_O": float(rec_prob[~blood_o].sum()),
        "high_pra_in_plan": int(in_plan[high].sum()), "urgent_in_plan": int(in_plan[urgent].sum()),
        "high_pra_viable": int(((rec_prob >= 0.10) & high).sum()),
        "mean_quality": float(np.nanmean(rec_q)) if in_plan.any() else float("nan"),
        "exp_quality_points": float(pool.exp_quality[sel].sum()),
        "qa_transplants": float(pool.qa_tx[sel].sum()),
        "share_low_mismatch": float(np.nanmean(rec_mm[in_plan] <= 2)) if in_plan.any() else float("nan"),
        "mean_wait_months_planned": float(df.loc[in_plan, "patient_waiting_months"].mean()) if in_plan.any() else float("nan"),
        "mean_cycle_success": float(prob.mean()) if len(sel) else float("nan"),
        "sim_mean": float(realised.mean()), "sim_p10": float(np.percentile(realised, 10)),
        "sim_p90": float(np.percentile(realised, 90)), "sim_p05": float(np.percentile(realised, 5)),
        "sim_p95": float(np.percentile(realised, 95)),
    }
    n_h, n_u = int(high.sum()), int(urgent.sum())
    out["mean_chance_high_pra"] = out["exp_high_pra"] / n_h
    out["mean_chance_urgent"] = out["exp_urgent"] / n_u
    out["mean_chance_all"] = out["exp_transplants"] / pool.n
    return out


def plan_table(x: np.ndarray, pool: CyclePool) -> pd.DataFrame:
    """Who gives to whom under a plan: one row per transplant in the selected cycles."""
    df = pool.df
    rows = []
    for no, k in enumerate(np.flatnonzero(x == 1), 1):
        c = pool.members[k]
        for t in range(len(c)):
            d, r = c[t], c[(t + 1) % len(c)]
            rows.append({"cycle_no": no, "cycle_size": len(c), "cycle_success_prob": round(float(pool.prob[k]), 4),
                         "donor_pair": df.at[d, "pair_id"], "donor_id": df.at[d, "donor_id"],
                         "donor_blood_type": df.at[d, "donor_blood_type"],
                         "patient_pair": df.at[r, "pair_id"], "patient_id": df.at[r, "patient_id"],
                         "patient_blood_type": df.at[r, "patient_blood_type"], "patient_pra_tier": df.at[r, "patient_pra_tier"],
                         "patient_cpra_pct": int(df.at[r, "patient_cpra_pct"]), "patient_urgency_score": int(df.at[r, "patient_urgency_score"]),
                         "hla_mismatches": int(pool.M[d, r]), "age_gap": int(abs(df.at[d, "donor_age"] - df.at[r, "patient_age"])),
                         "match_quality": float(pool.Q[d, r]), "crossmatch_success_prob": round(float(pool.P[d, r]), 3)})
    return pd.DataFrame(rows)
