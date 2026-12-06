"""
quick_start.py - the shortest path through the model: build the pool, run the proposed mechanism,
compare it with the maximum-expected-transplants plan, and save who gives to whom.

    python src/quick_start.py            (about a minute with Gurobi)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kpd_core as K            # noqa: E402
import kpd_mechanisms as M      # noqa: E402

df = K.load_pairs()                                   # 200 pairs from data/kpd_student_dataset.xlsx
pool = K.build_pool(df, xm_model="smooth")            # compatibility graph + every 2- and 3-way cycle
print(f"{len(df)} pairs, {len(pool.arcs):,} feasible donor-patient arcs, {pool.m:,} candidate cycles")

ref = M.reference_optima(pool)                        # E*, and each priority group's best case
result = M.fair_share_matching(pool, delta=0.05, retain=0.9, ref=ref)
print(f"stage 1  E* = {ref['E_star']:.2f} expected transplants")
print(f"stage 2  fair share theta* = {result['theta']:.3f}  (floors: sensitized {result['floor_high_pra']:.2f}, "
      f"urgent {result['floor_urgent']:.2f})")

for name, x in [("max expected transplants", ref["x_eff"]), ("fair-share matching", result["x"])]:
    s = K.scorecard(x, pool)
    print(f"{name:26s} expected {s['exp_transplants']:.2f} | sensitized {s['exp_high_pra']:.2f} | urgent {s['exp_urgent']:.2f} | "
          f"mean quality {s['mean_quality']:.1f} | 10th-90th pct of completed {s['sim_p10']:.0f}-{s['sim_p90']:.0f}")

out = Path(__file__).resolve().parents[1] / "output"
out.mkdir(exist_ok=True)
K.plan_table(result["x"], pool).to_csv(out / "quick_start_plan.csv", index=False)
print("plan written to output/quick_start_plan.csv")
