"""
run_experiments.py - every experiment in the report, written to output/ (tables as CSV, all numbers in results.json).

    python src/run_experiments.py                      full run (Gurobi recommended; HiGHS works but is slow)
    python src/run_experiments.py --sections bench,delta
    python src/run_experiments.py --quick 60           smoke test on the first 60 pairs

Sections
    graph      compatibility graph and cycle pool statistics (both crossmatch models)
    bench      reference optima and every allocation rule on the 200-pair pool
    delta      the proposed mechanism for different guardrails (delta)
    frontier   epsilon-constraint trade-off curves: volume vs High-PRA, urgent, match quality, inclusion
    weights    the proposed mechanism under different stage-3 point weights
    tier       robustness: the whole comparison with the tier-based crossmatch rates (95/55/10 %)
    groups     robustness: other definitions of the priority groups
    subpools   robustness: 12 random sub-pools of 150 pairs
    rounds     stochastic extension: two match runs with re-matching, Monte Carlo over crossmatch worlds
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kpd_core as K                                     # noqa: E402
import kpd_mechanisms as M                               # noqa: E402
import kpd_simulation as S                               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save(results: dict):
    with open(OUT / "results.json", "w") as fh:
        json.dump(results, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))


def load_results() -> dict:
    p = OUT / "results.json"
    return json.loads(p.read_text()) if p.exists() else {}


def row(name, x, pool, extra=None, n_sim=20000):
    sc = K.scorecard(x, pool, n_sim=n_sim)
    sc["rule"] = name
    if extra:
        sc.update(extra)
    return sc


def graph_stats(pool: K.CyclePool) -> dict:
    df, a = pool.df, pool.arcs
    n = len(df)
    indeg = np.bincount(a["patient_pair"], minlength=n)
    expdeg = np.bincount(a["patient_pair"], weights=a["p_success"], minlength=n)
    d = df.assign(abo_donors=indeg, expected_donors=expdeg)
    return {
        "pairs": n, "arcs": int(len(a)), "two_way_cycles": int(len(pool.C2)), "three_way_cycles": int(len(pool.C3)),
        "abo_donors_by_tier": d.groupby("patient_pra_tier")["abo_donors"].mean().round(2).to_dict(),
        "expected_donors_by_tier": d.groupby("patient_pra_tier")["expected_donors"].mean().round(2).to_dict(),
        "abo_donors_by_blood": d.groupby("patient_blood_type")["abo_donors"].mean().round(2).to_dict(),
        "expected_donors_by_blood": d.groupby("patient_blood_type")["expected_donors"].mean().round(2).to_dict(),
        "mean_arc_quality": float(a["quality"].mean()), "share_arcs_0to2_mismatch": float((a["hla_mismatches"] <= 2).mean()),
        "mean_cycle_prob_2": float(pool.prob[pool.size == 2].mean()) if len(pool.C2) else None,
        "mean_cycle_prob_3": float(pool.prob[pool.size == 3].mean()) if len(pool.C3) else None,
        "cycles_with_high_pra": int((pool.group_counts["high_pra"] > 0).sum()),
        "patients_with_no_abo_donor": int((indeg == 0).sum()),
        "patient_counts": {"tier": df["patient_pra_tier"].value_counts().to_dict(),
                           "blood": df["patient_blood_type"].value_counts().to_dict(),
                           "urgent": int(df["urgent"].sum()), "high_pra": int(df["high_pra"].sum()),
                           "urgent_and_high_pra": int((df["urgent"] & df["high_pra"]).sum())},
    }


def benchmarks(pool: K.CyclePool, delta=0.05, n_sim=20000, tag="", ref=None):
    """All rules on one pool. Returns (rows, ref, proposed dict, plans)."""
    ref = ref or M.reference_optima(pool)
    log(f"{tag} reference optima: E*={ref['E_star']:.3f}  I_H={ref['ideal_high_pra']:.3f}  I_U={ref['ideal_urgent']:.3f}")
    plans = {}
    plans["naive_max_cardinality"] = M.naive_max_cardinality(pool)
    plans["greedy"] = M.greedy(pool)
    plans["efficiency_two_way_only"] = M.efficiency(pool, two_way_only=True)
    plans["efficiency"] = ref["x_eff"]
    plans["equity"] = M.equity(pool)
    plans["points_cbs"] = M.points_rule(pool, "cbs")
    plans["points_optn"] = M.points_rule(pool, "optn")
    plans["points_ours_only"] = M.points_rule(pool, "ours")
    plans["strict_priority"] = M.strict_priority(pool)
    prop = M.fair_share_matching(pool, delta=delta, ref=ref)
    plans["proposed"] = prop["x"]
    rows = [row(k, v, pool, n_sim=n_sim) for k, v in plans.items()]
    for r in rows:
        log(f"{tag} {r['rule']:24s} E={r['exp_transplants']:6.2f} EH={r['exp_high_pra']:5.2f} EU={r['exp_urgent']:5.2f} "
            f"Q={r['mean_quality']:5.1f} planned={r['planned_transplants']:3d} sim[{r['sim_p10']:.0f},{r['sim_p90']:.0f}]")
    log(f"{tag} proposed theta*={prop['theta']:.4f} floors H={prop['floor_high_pra']:.3f} U={prop['floor_urgent']:.3f}")
    return rows, ref, prop, plans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="graph,bench,delta,retain,frontier,weights,tier,groups,subpools,rounds")
    ap.add_argument("--quick", type=int, default=0, help="use only the first N pairs (smoke test)")
    ap.add_argument("--scenarios", type=int, default=200, help="simulated worlds for the two-run experiment (the report uses 200)")
    ap.add_argument("--subpools", type=int, default=12)
    ap.add_argument("--delta", type=float, default=0.05)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True); (OUT / "plans").mkdir(exist_ok=True)
    sections = set(args.sections.split(","))
    res = load_results()
    df = K.load_pairs()
    if args.quick:
        df = df.iloc[:args.quick].reset_index(drop=True)
    res["meta"] = {"pairs": len(df), "delta": args.delta, "weights": M.Weights().__dict__, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    pool = K.build_pool(df, "smooth")
    log(f"pool: {len(df)} pairs, {len(pool.arcs):,} arcs, {len(pool.C2):,} two-way + {len(pool.C3):,} three-way cycles")
    pool.arcs.to_csv(OUT / "compatibility_graph_arcs.csv", index=False)

    if "graph" in sections:
        tier_pool = K.build_pool(df, "tier")
        res["graph"] = {"smooth": graph_stats(pool), "tier": graph_stats(tier_pool)}
        del tier_pool
        save(res); log("graph done")

    ref = None
    if sections & {"bench", "delta", "retain", "frontier", "weights", "rounds"}:
        ref = M.reference_optima(pool)
        res["reference"] = {k: v for k, v in ref.items() if not k.startswith("x_")}
        for k in ("x_eff", "x_ideal_high_pra", "x_ideal_urgent"):
            res["reference"][k.replace("x_", "scorecard_")] = K.scorecard(ref[k], pool, n_sim=5000)
        save(res)

    if "bench" in sections:
        rows, _, prop, plans = benchmarks(pool, args.delta, ref=ref)
        pd.DataFrame(rows).set_index("rule").to_csv(OUT / "benchmarks.csv")
        res["benchmarks"] = rows
        res["proposed"] = {k: v for k, v in prop.items() if k != "x"}
        for k in ("efficiency", "proposed", "points_cbs", "strict_priority"):
            K.plan_table(plans[k], pool).to_csv(OUT / "plans" / f"plan_{k}.csv", index=False)
        # Monte Carlo distribution of realised transplants for the two headline plans
        rng = np.random.default_rng(K.RNG_SEED)
        hist = {}
        for k in ("efficiency", "proposed"):
            sel = np.flatnonzero(plans[k] == 1)
            draws = (rng.random((20000, len(sel))) < pool.prob[sel]) @ pool.size[sel]
            hist[k] = np.bincount(draws.astype(int), minlength=int(pool.size[sel].sum()) + 1).tolist()
        res["mc_histogram"] = hist
        save(res); log("bench done")

    if "delta" in sections:
        out = []
        for d in [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]:
            p = M.fair_share_matching(pool, delta=d, ref=ref)
            r = row(f"delta={d}", p["x"], pool, {"delta": d, "theta": p["theta"], "floor_high_pra": p["floor_high_pra"],
                                                  "floor_urgent": p["floor_urgent"]}, n_sim=5000)
            out.append(r)
            log(f"delta {d:5.3f}: theta={p['theta']:.3f} E={r['exp_transplants']:.2f} EH={r['exp_high_pra']:.2f} "
                f"EU={r['exp_urgent']:.2f} Q={r['mean_quality']:.1f}")
            save({**res, "delta_sweep": out})
        res["delta_sweep"] = out
        pd.DataFrame(out).to_csv(OUT / "sensitivity_delta.csv", index=False)
        save(res); log("delta done")

    if "retain" in sections:
        theta = M.fair_share_theta(pool, ref, args.delta)
        out = []
        for a in [0.0, 0.5, 0.8, 0.9, 0.95, 1.0]:
            p = M.fair_share_matching(pool, delta=args.delta, retain=a, ref=ref, theta=theta)
            r = row(f"retain={a}", p["x"], pool, {"retain": a, "theta": theta, "floor_high_pra": p["floor_high_pra"],
                                                   "floor_urgent": p["floor_urgent"]}, n_sim=5000)
            out.append(r)
            log(f"retain {a:4.2f}: E={r['exp_transplants']:.2f} EH={r['exp_high_pra']:.2f} EU={r['exp_urgent']:.2f} Q={r['mean_quality']:.1f}")
        res["retain_sweep"] = out
        pd.DataFrame(out).to_csv(OUT / "sensitivity_retain.csv", index=False)
        save(res); log("retain done")

    if "frontier" in sections:
        eff = K.scorecard(ref["x_eff"], pool, n_sim=2000)
        fr = {}
        eh, eu = pool.group_exp("high_pra"), pool.group_exp("urgent")
        specs = {
            "high_pra": (eh, np.linspace(eff["exp_high_pra"], ref["ideal_high_pra"], 9)),
            "urgent": (eu, np.linspace(eff["exp_urgent"], ref["ideal_urgent"], 9)),
        }
        x_eq = M.equity(pool)
        q_lo, q_hi = eff["exp_quality_points"] / K.MAX_QUALITY, float(pool.exp_quality @ x_eq) / K.MAX_QUALITY
        specs["quality"] = (pool.exp_quality / K.MAX_QUALITY, np.linspace(q_lo, q_hi, 9))
        for g, (coef, levels) in specs.items():
            pts = []
            for lev in levels:
                x = M.max_volume_given(pool, coef, float(lev) * (1 - 1e-7))
                r = row(f"{g}>={lev:.3f}", x, pool, {"target": float(lev)}, n_sim=2000)
                pts.append(r)
                log(f"frontier {g}: target {lev:.3f} -> E={r['exp_transplants']:.2f} EH={r['exp_high_pra']:.2f} "
                    f"EU={r['exp_urgent']:.2f} Q={r['mean_quality']:.1f}")
            fr[g] = pts
            pd.DataFrame(pts).to_csv(OUT / f"frontier_{g}.csv", index=False)
            save({**res, "frontiers": fr})
        inc = []
        n_high = int(df["high_pra"].sum())
        for k in sorted({eff["high_pra_in_plan"], 30, 34, 36, n_high}):
            if k > n_high:
                continue
            try:
                x = M.inclusion_rule(pool, k)
            except RuntimeError as e:          # not every target is reachable in a small pool
                log(f"inclusion >= {k}: infeasible ({e})")
                continue
            r = row(f"include>={k}", x, pool, {"target": k}, n_sim=2000)
            inc.append(r)
            log(f"inclusion >= {k}: E={r['exp_transplants']:.2f} EH={r['exp_high_pra']:.2f} in plan={r['high_pra_in_plan']}")
        fr["inclusion"] = inc
        pd.DataFrame(inc).to_csv(OUT / "frontier_inclusion.csv", index=False)
        res["frontiers"] = fr
        save(res); log("frontier done")

    if "weights" in sections:
        theta = M.fair_share_theta(pool, ref, args.delta)
        variants = {
            "base (1.25, 0.75, 0.01, 0.5)": M.Weights(),
            "no quality bonus": M.Weights(quality=0.0),
            "quality bonus 1.0": M.Weights(quality=1.0),
            "urgency bonus 0.25": M.Weights(urgency=0.25),
            "urgency bonus 1.5": M.Weights(urgency=1.5),
            "no sensitisation bonus": M.Weights(sensitised=0.0),
            "sensitisation bonus 3.0": M.Weights(sensitised=3.0),
            "no waiting-time points": M.Weights(wait_per_month=0.0),
        }
        out = []
        for name, w in variants.items():
            p = M.fair_share_matching(pool, delta=args.delta, ref=ref, w=w, theta=theta)
            r = row(name, p["x"], pool, {"theta": theta}, n_sim=5000)
            out.append(r)
            log(f"weights {name:30s} E={r['exp_transplants']:.2f} EH={r['exp_high_pra']:.2f} EU={r['exp_urgent']:.2f} Q={r['mean_quality']:.1f}")
        res["weights_sweep"] = out
        pd.DataFrame(out).to_csv(OUT / "sensitivity_weights.csv", index=False)
        save(res); log("weights done")

    if "tier" in sections:
        tpool = K.build_pool(df, "tier")
        rows, tref, tprop, _ = benchmarks(tpool, args.delta, n_sim=5000, tag="[tier]")
        res["tier_model"] = {"benchmarks": rows, "reference": {k: v for k, v in tref.items() if not k.startswith("x_")},
                             "proposed": {k: v for k, v in tprop.items() if k != "x"}}
        pd.DataFrame(rows).set_index("rule").to_csv(OUT / "benchmarks_tier_model.csv")
        del tpool
        save(res); log("tier done")

    if "groups" in sections:
        out = []
        for name, hp_min, urg_min in [("High-PRA = cPRA >= 90", 90, 4), ("urgent = score 5 only", 80, 5)]:
            d2 = df.copy()
            d2["high_pra"] = d2["patient_cpra_pct"] >= hp_min
            d2["urgent"] = d2["patient_urgency_score"] >= urg_min
            gp = K.CyclePool(d2, pool.arcs, pool.C2, pool.C3, pool.quality_bonus)
            gref = M.reference_optima(gp)
            eff = row(f"{name} | efficiency", gref["x_eff"], gp, n_sim=2000)
            p = M.fair_share_matching(gp, delta=args.delta, ref=gref)
            r = row(f"{name} | proposed", p["x"], gp, {"theta": p["theta"], "ideal_high_pra": gref["ideal_high_pra"],
                                                        "ideal_urgent": gref["ideal_urgent"]}, n_sim=2000)
            out += [eff, r]
            log(f"groups {name}: eff EH={eff['exp_high_pra']:.2f} EU={eff['exp_urgent']:.2f} | proposed E={r['exp_transplants']:.2f} "
                f"EH={r['exp_high_pra']:.2f} EU={r['exp_urgent']:.2f} theta={p['theta']:.3f}")
        res["group_definitions"] = out
        pd.DataFrame(out).to_csv(OUT / "robustness_group_definitions.csv", index=False)
        save(res); log("groups done")

    if "subpools" in sections:
        out = []
        rng = np.random.default_rng(2026)
        for s in range(args.subpools):
            keep = np.sort(rng.choice(len(df), size=min(150, len(df) - 5), replace=False))
            sp_pool = K.pool_from(df, pool.arcs, keep)
            sref = M.reference_optima(sp_pool)
            e = K.scorecard(sref["x_eff"], sp_pool, n_sim=2000)
            c = K.scorecard(M.points_rule(sp_pool, "cbs"), sp_pool, n_sim=2000)
            p = M.fair_share_matching(sp_pool, delta=args.delta, ref=sref)
            pr = K.scorecard(p["x"], sp_pool, n_sim=2000)
            rec = {"subpool": s, "E_star": sref["E_star"], "ideal_high_pra": sref["ideal_high_pra"], "ideal_urgent": sref["ideal_urgent"],
                   "eff_E": e["exp_transplants"], "eff_EH": e["exp_high_pra"], "eff_EU": e["exp_urgent"], "eff_Q": e["mean_quality"],
                   "cbs_E": c["exp_transplants"], "cbs_EH": c["exp_high_pra"], "cbs_EU": c["exp_urgent"],
                   "prop_E": pr["exp_transplants"], "prop_EH": pr["exp_high_pra"], "prop_EU": pr["exp_urgent"],
                   "prop_Q": pr["mean_quality"], "theta": p["theta"]}
            out.append(rec)
            log(f"subpool {s}: E*={rec['E_star']:.2f} eff EH={rec['eff_EH']:.2f} -> prop E={rec['prop_E']:.2f} EH={rec['prop_EH']:.2f} "
                f"EU {rec['eff_EU']:.2f}->{rec['prop_EU']:.2f} theta={rec['theta']:.3f}")
            save({**res, "subpools": out})
        res["subpools"] = out
        pd.DataFrame(out).to_csv(OUT / "robustness_subpools.csv", index=False)
        save(res); log("subpools done")

    if "rounds" in sections:
        ref = ref or M.reference_optima(pool)
        x_eff = ref["x_eff"]
        x_prop = M.fair_share_matching(pool, delta=args.delta, ref=ref)["x"]
        policies = {"efficiency": (lambda p: M.efficiency(p), x_eff),
                    "proposed": (lambda p: M.fair_share_matching(p, delta=args.delta)["x"], x_prop)}
        out = []
        for s in range(args.scenarios):
            U = S.draw_world(pool.n, 10_000 + s)
            rec = {"scenario": s}
            for name, (pol, x1) in policies.items():
                o = S.two_runs(pool, pol, U, x_run1=x1)
                rec.update({f"{name}_{k}": v for k, v in o.items()})
            pi = S.perfect_information(pool, U, lambda p, obj, columns: K.solve(p, obj, columns=columns))
            rec.update({f"perfect_info_{k}": v for k, v in pi.items()})
            out.append(rec)
            log(f"world {s}: eff {rec['efficiency_run1_tx']}+{rec['efficiency_run2_tx']} (H {rec['efficiency_total_high_pra']}) | "
                f"prop {rec['proposed_run1_tx']}+{rec['proposed_run2_tx']} (H {rec['proposed_total_high_pra']}) | "
                f"perfect info {pi['tx']}")
            if s % 5 == 4 or s == args.scenarios - 1:
                save({**res, "two_runs": out})
        res["two_runs"] = out
        pd.DataFrame(out).to_csv(OUT / "simulation_two_runs.csv", index=False)
        save(res); log("rounds done")

    res["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["meta"]["runtime_seconds"] = time.time() - T0
    res["meta"]["solver_log_tail"] = K.SOLVER_LOG[-5:]
    res["meta"]["solvers_used"] = sorted({s.split(":")[0] for s in K.SOLVER_LOG if ":" in s and not s.startswith("gurobi unavailable")})
    save(res)
    log("all done")


if __name__ == "__main__":
    main()
