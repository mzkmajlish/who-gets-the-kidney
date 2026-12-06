"""
facts.py - collect every number quoted in the outline, report and slides from output/results.json,
so the documents always match the model output.   python src/facts.py  ->  output/facts.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "output" / "results.json").read_text())


def b(rule):
    return next(r for r in R["benchmarks"] if r["rule"] == rule)


eff, prop = b("efficiency"), b("proposed")
ref = R["reference"]
g = R["graph"]["smooth"]
F = {
    "pairs": g["pairs"], "arcs": g["arcs"], "c2": g["two_way_cycles"], "c3": g["three_way_cycles"],
    "cycles": g["two_way_cycles"] + g["three_way_cycles"],
    "abo_high": g["abo_donors_by_tier"]["High"], "exp_high": g["expected_donors_by_tier"]["High"],
    "abo_low": g["abo_donors_by_tier"]["Low"], "exp_low": g["expected_donors_by_tier"]["Low"],
    "abo_med": g["abo_donors_by_tier"]["Medium"], "exp_med": g["expected_donors_by_tier"]["Medium"],
    "abo_O": g["abo_donors_by_blood"]["O"], "abo_A": g["abo_donors_by_blood"]["A"],
    "abo_B": g["abo_donors_by_blood"]["B"], "abo_AB": g["abo_donors_by_blood"]["AB"],
    "n_high": g["patient_counts"]["high_pra"], "n_urgent": g["patient_counts"]["urgent"],
    "n_both": g["patient_counts"]["urgent_and_high_pra"], "n_O": g["patient_counts"]["blood"]["O"],
    "E_star": ref["E_star"], "I_H": ref["ideal_high_pra"], "I_U": ref["ideal_urgent"],
    "eff": eff, "prop": prop, "rules": {r["rule"]: r for r in R["benchmarks"]},
    "theta": R["proposed"]["theta"], "delta": R["proposed"]["delta"], "retain": R["proposed"]["retain"],
    "floor_H": R["proposed"]["floor_high_pra"], "floor_U": R["proposed"]["floor_urgent"],
}
F["prop_cost_pct"] = 100 * (F["E_star"] - prop["exp_transplants"]) / F["E_star"]
F["prop_gain_H_pct"] = 100 * (prop["exp_high_pra"] - eff["exp_high_pra"]) / eff["exp_high_pra"]
F["prop_gain_U_pct"] = 100 * (prop["exp_urgent"] - eff["exp_urgent"]) / eff["exp_urgent"]
F["prop_gain_Q"] = prop["mean_quality"] - eff["mean_quality"]
if "delta_sweep" in R:
    D = sorted(R["delta_sweep"], key=lambda r: r["delta"])
    F["delta_sweep"] = [{k: r[k] for k in ("delta", "theta", "exp_transplants", "exp_high_pra", "exp_urgent", "mean_quality")} for r in D]
    mc = []
    for a, c in zip(D[:-1], D[1:]):
        dE = a["exp_transplants"] - c["exp_transplants"]; dH = c["exp_high_pra"] - a["exp_high_pra"]
        mc.append({"from": a["delta"], "to": c["delta"], "transplants_per_extra_high_pra": dE / dH if dH > 1e-9 else None})
    F["marginal_cost"] = mc
for k in ("retain_sweep", "weights_sweep"):
    if k in R:
        F[k] = [{kk: r[kk] for kk in ("rule", "exp_transplants", "exp_high_pra", "exp_urgent", "mean_quality")} for r in R[k]]
if "two_runs" in R:
    T = R["two_runs"]
    avg = lambda key: sum(t[key] for t in T) / len(T)
    F["two_runs"] = {k: avg(k) for k in T[0] if k != "scenario"}
    F["two_runs"]["n"] = len(T)
if "tier_model" in R:
    tb = {r["rule"]: r for r in R["tier_model"]["benchmarks"]}
    F["tier"] = {"E_star": R["tier_model"]["reference"]["E_star"], "I_H": R["tier_model"]["reference"]["ideal_high_pra"],
                 "eff": tb["efficiency"], "prop": tb["proposed"], "cbs": tb["points_cbs"], "strict": tb["strict_priority"],
                 "theta": R["tier_model"]["proposed"]["theta"]}
if "subpools" in R:
    S = R["subpools"]
    F["subpools"] = {"n": len(S),
                     "cost_pct": [100 * (s["E_star"] - s["prop_E"]) / s["E_star"] for s in S],
                     "gain_H_pct": [100 * (s["prop_EH"] - s["eff_EH"]) / s["eff_EH"] for s in S],
                     "gain_U_pct": [100 * (s["prop_EU"] - s["eff_EU"]) / s["eff_EU"] for s in S]}
(ROOT / "output" / "facts.json").write_text(json.dumps(F, indent=1))
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in F.items()
                  if not isinstance(v, (dict, list))}, indent=1))
