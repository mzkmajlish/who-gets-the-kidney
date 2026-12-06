"""
report_numbers.py - every number quoted in the written report and the slides, formatted, from output/results.json.
    python src/report_numbers.py   ->  output/report_numbers.json
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "output" / "results.json").read_text())
N = {}
f0 = lambda x: f"{x:,.0f}"
f1 = lambda x: f"{x:,.1f}"
f2 = lambda x: f"{x:,.2f}"
pc0 = lambda x: f"{x:.0f}%"
pc1 = lambda x: f"{x:.1f}%"

g = R["graph"]["smooth"]; gt = R["graph"]["tier"]
N.update(pairs=g["pairs"], arcs=f0(g["arcs"]), c2=f0(g["two_way_cycles"]), c3=f0(g["three_way_cycles"]),
         cycles=f0(g["two_way_cycles"] + g["three_way_cycles"]),
         n_high=g["patient_counts"]["high_pra"], n_urgent=g["patient_counts"]["urgent"],
         n_both=g["patient_counts"]["urgent_and_high_pra"], n_O=g["patient_counts"]["blood"]["O"],
         n_low=g["patient_counts"]["tier"]["Low"], n_med=g["patient_counts"]["tier"]["Medium"],
         p2=f2(g["mean_cycle_prob_2"]), p3=f2(g["mean_cycle_prob_3"]), mean_arc_quality=f0(g["mean_arc_quality"]))
for t, k in (("High", "high"), ("Low", "low"), ("Medium", "med")):
    N[f"abo_{k}"] = f0(g["abo_donors_by_tier"][t]); N[f"exp_{k}"] = f0(g["expected_donors_by_tier"][t])
    N[f"tier_exp_{k}"] = f0(gt["expected_donors_by_tier"][t])
for b in ("O", "A", "B", "AB"):
    N[f"abo_{b}"] = f0(g["abo_donors_by_blood"][b]); N[f"exp_{b}"] = f0(g["expected_donors_by_blood"][b])

B = {r["rule"]: r for r in R["benchmarks"]}
eff, prop = B["efficiency"], B["proposed"]
for k, r in B.items():
    N[k] = {"E": f1(r["exp_transplants"]), "EH": f2(r["exp_high_pra"]), "EU": f1(r["exp_urgent"]), "Q": f1(r["mean_quality"]),
            "planned": r["planned_transplants"], "Hplan": r["high_pra_in_plan"], "Hviable": r["high_pra_viable"],
            "p10": f0(r["sim_p10"]), "p90": f0(r["sim_p90"]), "cycles": r["cycles"], "two": r["two_way"], "three": r["three_way"],
            "O": f1(r["exp_blood_O"]), "cost_pct": pc1(100 * (eff["exp_transplants"] - r["exp_transplants"]) / eff["exp_transplants"]),
            "success": f2(r["mean_cycle_success"]), "wait": f1(r["mean_wait_months_planned"])}
ref = R["reference"]
N.update(Estar=f1(ref["E_star"]), IH=f2(ref["ideal_high_pra"]), IU=f1(ref["ideal_urgent"]),
         IH_volume=f1(ref["scorecard_ideal_high_pra"]["exp_transplants"]), IU_volume=f1(ref["scorecard_ideal_urgent"]["exp_transplants"]),
         eff_share_H=pc0(100 * eff["exp_high_pra"] / ref["ideal_high_pra"]), eff_share_U=pc0(100 * eff["exp_urgent"] / ref["ideal_urgent"]))
P = R["proposed"]
N.update(theta=f2(P["theta"]), theta_pct=pc0(100 * P["theta"]), floorH=f2(P["floor_high_pra"]), floorU=f1(P["floor_urgent"]),
         floor_share=pc0(100 * P["theta"] * P["retain"]), guardrail=f1(P["guardrail"]), delta_pct=pc0(100 * P["delta"]),
         retain_pct=pc0(100 * P["retain"]),
         prop_cost=f1(eff["exp_transplants"] - prop["exp_transplants"]),
         prop_cost_pct=pc1(100 * (eff["exp_transplants"] - prop["exp_transplants"]) / eff["exp_transplants"]),
         prop_gain_H=pc0(100 * (prop["exp_high_pra"] - eff["exp_high_pra"]) / eff["exp_high_pra"]),
         prop_gain_U=pc0(100 * (prop["exp_urgent"] - eff["exp_urgent"]) / eff["exp_urgent"]),
         prop_gain_Q=f1(prop["mean_quality"] - eff["mean_quality"]),
         prop_share_H=pc0(100 * prop["exp_high_pra"] / ref["ideal_high_pra"]), prop_share_U=pc0(100 * prop["exp_urgent"] / ref["ideal_urgent"]),
         prop_O_change=pc1(100 * (prop["exp_blood_O"] - eff["exp_blood_O"]) / eff["exp_blood_O"]))
N["naive_ratio"] = pc0(100 * B["naive_max_cardinality"]["exp_transplants"] / B["naive_max_cardinality"]["planned_transplants"])
N["eff_ratio"] = pc0(100 * eff["exp_transplants"] / eff["planned_transplants"])
N["threeway_gain"] = f1(eff["exp_transplants"] - B["efficiency_two_way_only"]["exp_transplants"])
N["greedy_gap_pct"] = pc1(100 * (eff["exp_transplants"] - B["greedy"]["exp_transplants"]) / eff["exp_transplants"])
N["strict_cost_pct"] = pc0(100 * (eff["exp_transplants"] - B["strict_priority"]["exp_transplants"]) / eff["exp_transplants"])
N["equity_cost"] = f1(eff["exp_transplants"] - B["equity"]["exp_transplants"])

D = sorted(R["delta_sweep"], key=lambda r: r["delta"])
N["delta_rows"] = [[pc1(100 * r["delta"]).replace(".0%", "%"), f2(r["theta"]), f1(r["exp_transplants"]), f2(r["exp_high_pra"]),
                    f1(r["exp_urgent"]), f1(r["mean_quality"])] for r in D]
mc = []
for a, c in zip(D[:-1], D[1:]):
    dE = a["exp_transplants"] - c["exp_transplants"]; dH = c["exp_high_pra"] - a["exp_high_pra"]
    mc.append((a["delta"], c["delta"], dE / dH if dH > 1e-9 else float("nan")))
upto = [m for a, b, m in mc if b <= P["delta"] + 1e-9]
beyond = [m for a, b, m in mc if a >= 0.1 - 1e-9]
N["mc_upto"] = f1(sum(upto) / len(upto)); N["mc_next"] = f1([m for a, b, m in mc if abs(a - P["delta"]) < 1e-9][0])
N["mc_beyond"] = f1(min(beyond))
N["mc_rows"] = [[f"{100*a:g}% to {100*b:g}%", f1(m)] for a, b, m in mc]
N["retain_rows"] = [[f"{r['retain']:.2f}".rstrip("0").rstrip(".") if r["retain"] not in (0, 1) else f"{r['retain']:.0f}",
                     f1(r["exp_transplants"]), f2(r["exp_high_pra"]), f1(r["exp_urgent"]), f1(r["mean_quality"])]
                    for r in sorted(R["retain_sweep"], key=lambda r: r["retain"])]
N["weights_rows"] = [[r["rule"], f1(r["exp_transplants"]), f2(r["exp_high_pra"]), f1(r["exp_urgent"]), f1(r["mean_quality"])]
                     for r in R["weights_sweep"]]
FU = sorted(R["frontiers"]["urgent"], key=lambda r: r["exp_urgent"])
near21 = min(FU, key=lambda r: abs(r["exp_urgent"] - 21.0))
N["urgent_frontier_EU"] = f1(near21["exp_urgent"]); N["urgent_frontier_cost"] = f1(ref["E_star"] - near21["exp_transplants"])
FQ = sorted(R["frontiers"]["quality"], key=lambda r: r["mean_quality"])
q72 = [r for r in FQ if r["mean_quality"] < 75][-1]
N["quality_frontier_Q"] = f1(q72["mean_quality"]); N["quality_frontier_cost"] = f2(ref["E_star"] - q72["exp_transplants"])
FH = sorted(R["frontiers"]["high_pra"], key=lambda r: r["exp_high_pra"])
N["high_frontier_rows"] = [[f2(r["exp_high_pra"]), f1(r["exp_transplants"]), f1(r["exp_urgent"])] for r in FH]
N["high_frontier_375"] = f1([r for r in FH if r["exp_high_pra"] >= 3.7][0]["exp_transplants"])
N["inclusion_rows"] = [[r["high_pra_in_plan"], f1(r["exp_transplants"]), f2(r["exp_high_pra"]), r["high_pra_viable"]]
                       for r in R["frontiers"]["inclusion"]]
inc = {r["high_pra_in_plan"]: r for r in R["frontiers"]["inclusion"]}
N["incl_all_EH"] = f2(inc[max(inc)]["exp_high_pra"]); N["incl_all_E"] = f1(inc[max(inc)]["exp_transplants"])
N["incl_all_viable"] = inc[max(inc)]["high_pra_viable"]

TB = {r["rule"]: r for r in R["tier_model"]["benchmarks"]}
te, tp = TB["efficiency"], TB["proposed"]
N["tier"] = {"Estar": f1(R["tier_model"]["reference"]["E_star"]), "IH": f2(R["tier_model"]["reference"]["ideal_high_pra"]),
             "theta": f2(R["tier_model"]["proposed"]["theta"]),
             "rows": [[k, f1(r["exp_transplants"]), f2(r["exp_high_pra"]), f1(r["exp_urgent"]), f1(r["mean_quality"])] for k, r in TB.items()],
             "cost_pct": pc1(100 * (te["exp_transplants"] - tp["exp_transplants"]) / te["exp_transplants"]),
             "gain_H": pc0(100 * (tp["exp_high_pra"] - te["exp_high_pra"]) / te["exp_high_pra"]),
             "gain_U": pc0(100 * (tp["exp_urgent"] - te["exp_urgent"]) / te["exp_urgent"]),
             "dQ": f1(tp["mean_quality"] - te["mean_quality"]), "eff_EH": f2(te["exp_high_pra"]), "prop_EH": f2(tp["exp_high_pra"]),
             "strict_E": f1(TB["strict_priority"]["exp_transplants"]), "cbs_EH": f2(TB["points_cbs"]["exp_high_pra"])}
GD = R["group_definitions"]
N["groups_rows"] = [[r["rule"], f1(r["exp_transplants"]), f2(r["exp_high_pra"]), f1(r["exp_urgent"]), f1(r["mean_quality"])] for r in GD]
gd = {r["rule"]: r for r in GD}
a, b = gd["High-PRA = cPRA >= 90 | efficiency"], gd["High-PRA = cPRA >= 90 | proposed"]
N["g90_gain"] = pc0(100 * (b["exp_high_pra"] - a["exp_high_pra"]) / a["exp_high_pra"]); N["g90_eff"] = f2(a["exp_high_pra"]); N["g90_prop"] = f2(b["exp_high_pra"])
a, b = gd["urgent = score 5 only | efficiency"], gd["urgent = score 5 only | proposed"]
N["u5_gain"] = pc0(100 * (b["exp_urgent"] - a["exp_urgent"]) / a["exp_urgent"]); N["u5_eff"] = f1(a["exp_urgent"]); N["u5_prop"] = f1(b["exp_urgent"])
S = R["subpools"]
cost = [100 * (s["E_star"] - s["prop_E"]) / s["E_star"] for s in S]
gh = [100 * (s["prop_EH"] - s["eff_EH"]) / s["eff_EH"] for s in S]
gu = [100 * (s["prop_EU"] - s["eff_EU"]) / s["eff_EU"] for s in S]
dq = [s["prop_Q"] - s["eff_Q"] for s in S]
N["sub"] = {"n": len(S), "cost_min": pc1(min(cost)), "cost_max": pc1(max(cost)), "cost_mean": pc1(sum(cost) / len(cost)),
            "gh_min": pc0(min(gh)), "gh_max": pc0(max(gh)), "gh_mean": pc0(sum(gh) / len(gh)),
            "gu_min": pc0(min(gu)), "gu_max": pc0(max(gu)), "gu_mean": pc0(sum(gu) / len(gu))}
if "two_runs" in R:
    T = R["two_runs"]; n = len(T)
    mean = lambda k: sum(t[k] for t in T) / n
    sd = lambda k: math.sqrt(sum((t[k] - mean(k)) ** 2 for t in T) / (n - 1))
    diff = [t["proposed_total_tx"] - t["efficiency_total_tx"] for t in T]
    md = sum(diff) / n; sdd = math.sqrt(sum((d - md) ** 2 for d in diff) / (n - 1))
    N["runs"] = {"n": n, **{k: f1(mean(k)) for k in T[0] if k != "scenario"},
                 "diff": f1(md), "diff_se": f1(sdd / math.sqrt(n)),
                 "cost_pct": pc1(-100 * md / mean("efficiency_total_tx")),
                 "gain_H": pc0(100 * (mean("proposed_total_high_pra") - mean("efficiency_total_high_pra")) / mean("efficiency_total_high_pra")),
                 "gain_U": pc0(100 * (mean("proposed_total_urgent") - mean("efficiency_total_urgent")) / mean("efficiency_total_urgent")),
                 "se_eff": f1(sd("efficiency_total_tx") / math.sqrt(n)), "se_prop": f1(sd("proposed_total_tx") / math.sqrt(n)),
                 "pi_ratio": f1(mean("perfect_info_tx") / eff["exp_transplants"])}
# one row per robustness scenario: volume given up, gain for the sensitized and urgent groups, change in match quality
def rob(label, e, p):
    return [label, pc1(100 * (e["exp_transplants"] - p["exp_transplants"]) / e["exp_transplants"]),
            pc0(100 * (p["exp_high_pra"] - e["exp_high_pra"]) / e["exp_high_pra"]),
            pc0(100 * (p["exp_urgent"] - e["exp_urgent"]) / e["exp_urgent"]), f"{p['mean_quality'] - e['mean_quality']:+.1f}"]
N["robust_rows"] = [rob("Base case (crossmatch chance = 1 - cPRA/100)", eff, prop),
                    rob("Tier crossmatch rates (95%, 55%, 10%)", te, tp),
                    rob("Highly sensitized = cPRA of 90 or more", gd["High-PRA = cPRA >= 90 | efficiency"],
                        gd["High-PRA = cPRA >= 90 | proposed"]),
                    rob("Urgent = score 5 only", gd["urgent = score 5 only | efficiency"], gd["urgent = score 5 only | proposed"]),
                    [f"{len(S)} random pools of 150 pairs (range)", f"{min(cost):.1f} to {pc1(max(cost))}",
                     f"{min(gh):.0f} to {pc0(max(gh))}", f"{min(gu):.0f} to {pc0(max(gu))}",
                     f"{min(dq):+.1f} to {max(dq):+.1f}"]]
if "runs" in N:
    N["robust_rows"].append([f"Two match runs with re-matching ({N['runs']['n']} simulated worlds)", N["runs"]["cost_pct"],
                             N["runs"]["gain_H"], N["runs"]["gain_U"], "n/a"])
# probability-weighted match quality, blood group O shares, overlap of the CBS and volume plans, cost range over all tests
N["pw_Q_eff"] = f1(eff["exp_quality_points"] / eff["exp_transplants"]); N["pw_Q_prop"] = f1(prop["exp_quality_points"] / prop["exp_transplants"])
N["pw_Q_gain"] = f1(prop["exp_quality_points"] / prop["exp_transplants"] - eff["exp_quality_points"] / eff["exp_transplants"])
N["O_share_pool"] = pc0(100 * g["patient_counts"]["blood"]["O"] / g["pairs"])
N["O_share_eff"] = pc1(100 * eff["exp_blood_O"] / eff["exp_transplants"]); N["O_share_prop"] = pc1(100 * prop["exp_blood_O"] / prop["exp_transplants"])
N["sub_dq_min"] = f"{min(dq):+.1f}"; N["sub_dq_max"] = f"{max(dq):+.1f}"
all_costs = [100 * (e["exp_transplants"] - p["exp_transplants"]) / e["exp_transplants"] for e, p in
             ((eff, prop), (te, tp), (gd["High-PRA = cPRA >= 90 | efficiency"], gd["High-PRA = cPRA >= 90 | proposed"]),
              (gd["urgent = score 5 only | efficiency"], gd["urgent = score 5 only | proposed"]))] + cost
if "two_runs" in R:
    all_costs.append(-100 * md / mean("efficiency_total_tx"))
N["cost_all_min"] = pc1(min(all_costs)); N["cost_all_max"] = pc1(max(all_costs))
import csv
def plan_sets(name):
    rows = list(csv.DictReader(open(ROOT / "output" / "plans" / f"plan_{name}.csv")))
    cyc = {}
    for r in rows:
        cyc.setdefault(r["cycle_no"], set()).add(r["donor_pair"])
    return {frozenset(v) for v in cyc.values()}, {r["patient_pair"] for r in rows}
ce, pe = plan_sets("efficiency"); cc, pcb = plan_sets("points_cbs")
N["cbs_common_cycles"] = len(ce & cc); N["cbs_cycles"] = len(cc); N["cbs_common_patients"] = len(pe & pcb); N["cbs_patients"] = len(pcb)
# who pays: expected transplants for the patients in neither priority group (cPRA below 80 and urgency below 4)
def exp_neither(name):
    rows = csv.DictReader(open(ROOT / "output" / "plans" / f"plan_{name}.csv"))
    return sum(float(r["cycle_success_prob"]) for r in rows
               if float(r["patient_cpra_pct"]) < 80 and int(r["patient_urgency_score"]) < 4)
pcount = g["patient_counts"]
N["n_neither"] = g["pairs"] - pcount["high_pra"] - pcount["urgent"] + pcount["urgent_and_high_pra"]
en, pn = exp_neither("efficiency"), exp_neither("proposed")
N["neither_eff"] = f1(en); N["neither_prop"] = f1(pn); N["neither_loss"] = f1(en - pn); N["neither_loss_pct"] = pc0(100 * (en - pn) / en)
# money: the Kidney Foundation of Canada puts the saving from a transplant instead of dialysis at up to $84,000 a year
SAVING = 84_000
N["prop_extra_H"] = f2(prop["exp_high_pra"] - eff["exp_high_pra"]); N["prop_extra_U"] = f1(prop["exp_urgent"] - eff["exp_urgent"])
N["dollars_one_run"] = f"${round(SAVING * (eff['exp_transplants'] - prop['exp_transplants']), -4):,.0f}"
if "runs" in N:
    N["dollars_two_runs"] = f"${round(SAVING * abs(md), -4):,.0f}"
(ROOT / "output" / "report_numbers.json").write_text(json.dumps(N, indent=1))
print(json.dumps({k: v for k, v in N.items() if not isinstance(v, (list, dict))}, indent=0)[:3000])
