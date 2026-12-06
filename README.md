# Who Gets the Kidney? Fair-Share Matching for Kidney Paired Donation

🏆 **Winning project** at the OMIS 4000 final presentations, judged by a panel of industry professionals (Schulich School of Business, York University, December 2026).

In kidney paired donation, a patient whose willing donor is incompatible swaps donors with other pairs. At each match run the program picks which two-way and three-way swaps to propose. A swap only happens if every final crossmatch in it passes, so a plan that looks big on paper can deliver far fewer transplants. The rule also decides who gets a real chance: highly sensitized patients, who react against most donors, and urgent patients compete with everyone else for the same swaps.

We built the compatibility graph for a 200-pair pool, listed all 228,262 possible exchanges, and used Python and Gurobi to compare ten allocation rules, including Canada's CBS points and the US OPTN points. Our proposal, **fair-share matching**, gives both priority groups the same share of their best case at a known, capped cost in total transplants.

This repository has the model, every result and figure, the final report and the slides.

## Results

Per match run, against the plan with the most expected transplants:

| Measure | Max expected transplants | Fair-share matching | Change |
|---|---|---|---|
| Expected transplants, all patients | 61.2 | 58.7 | -4.1% |
| Highly sensitized patients (cPRA 80 or more) | 1.64 | 2.27 | +38% |
| Urgent patients (urgency score 4 or 5) | 12.9 | 16.8 | +30% |
| Average match quality (10 to 150 points) | 61.6 | 67.6 | +5.9 points |
| Sensitized patients with a real chance (10% or more) | 6 | 11 | +5 patients |

Other findings:

* **Planning for certainty backfires.** A plan that treats every pairing as certain proposes 137 transplants but only about 30 are expected to happen. Planning on expected transplants gives a plan of about the same size that delivers 61.2.
* **Point systems barely help priority groups.** The CBS and OPTN point rules stay within 1% of maximum volume but give sensitized patients only 1.73 and 1.70 expected transplants. Strict priority reaches their best case (4.05) but loses 62% of all transplants.
* **Fairness on paper backfires.** A quota that forces all 38 sensitized patients into the plan lowers their expected transplants to 1.10, and only 3 of them keep a real chance.
* **The gains hold over time.** Over two match runs with re-matching (200 simulated worlds) the volume gap shrinks to 1.8 transplants (2.3%), and both groups keep their gains (+18% and +24%).
* **The gains are robust.** Under other crossmatch rates, stricter group definitions and 12 random sub-pools of 150 pairs, the volume given up stays between 2.3% and 4.9% and both groups gain every time.

## How fair-share matching works

1. **Benchmarks.** The most expected transplants any plan can deliver (61.2 per run), and each priority group's best case on its own (4.05 for sensitized patients, 23.7 for urgent patients).
2. **Fair share.** The largest share of its own best case that both groups can reach at the same time while total expected transplants stay at least 95% of the maximum (the 5% guardrail). Here the share is 62%.
3. **The plan.** Each group keeps at least 90% of that share as a floor. Among the plans that meet the guardrail and both floors, the rule picks the one with the most expected priority points, anchored on the Canadian Blood Services scale, with a bonus for match quality.

Each stage is an integer program with one binary decision per possible exchange (228,262 in all) and one constraint per pair. Gurobi solves each stage in seconds.

## Documents

* [Final report (PDF)](docs/Who_Gets_the_Kidney_Final_Report.pdf)
* [Presentation slides (PDF)](docs/Who_Gets_the_Kidney_Slides.pdf)

## Quick start

The course dataset is not included in this repository (see [data/README.md](data/README.md)). With the dataset in `data/`:

```
pip install -r requirements.txt
python src/quick_start.py          # the proposed rule against maximum expected transplants (about a minute)
python src/run_experiments.py      # every experiment in the report (about half an hour with Gurobi)
python src/make_figures.py         # the figures, from output/results.json
python src/report_numbers.py       # the numbers quoted in the report, from output/results.json
```

`run_experiments.py` can also run one part at a time, for example `python src/run_experiments.py --sections bench,delta` (sections: graph, bench, delta, retain, frontier, weights, tier, groups, subpools, rounds; `--scenarios` sets the number of simulated worlds for `rounds`, 200 by default). Each run merges its results into `output/results.json`.

Gurobi is used when its licence covers the model size (228,262 binary variables). The free pip licence does not, so without an academic licence the code switches automatically to the open-source HiGHS solver (through SciPy). HiGHS solves the same model but much more slowly. Every result here comes from Gurobi 13.0.3 (academic licence) with Python 3.12 on Windows 11, and the run logs are in `logs/`.

## Repository layout

| Path | What it is |
|---|---|
| `src/kpd_core.py` | Data loading and checks, compatibility graph (blood-group rules, HLA mismatches, age score, match quality, crossmatch probability), cycle enumeration, the cycle-selection model (Gurobi, or HiGHS as a fallback), a feasibility check on every plan, and the scorecard used to evaluate every plan. |
| `src/kpd_mechanisms.py` | Every allocation rule: the benchmarks (plan on paper, greedy, maximum expected transplants, maximum expected quality, Canadian CBS points, US OPTN points, strict priority, the quota rule) and the proposed three-stage rule, `fair_share_matching`. |
| `src/kpd_simulation.py` | Two consecutive match runs with re-matching over simulated crossmatch outcomes, and the perfect-information bound. |
| `src/run_experiments.py` | Runs every experiment and writes `output/`. |
| `src/make_figures.py` | The seven figures in `output/figures/`, from `output/results.json`. |
| `src/report_numbers.py` | Collects every number quoted in the report and slides into `output/report_numbers.json`. |
| `src/facts.py` | The numbers used in the project outline, into `output/facts.json`. |
| `src/quick_start.py` | Short demonstration. |
| `output/results.json` | Every number produced by the experiments. |
| `output/benchmarks.csv`, `output/benchmarks_tier_model.csv` | Scorecard of every rule (base crossmatch model and tier rates). |
| `output/sensitivity_*.csv`, `output/frontier_*.csv`, `output/robustness_*.csv`, `output/simulation_two_runs.csv` | Experiment tables. |
| `output/plans/plan_*.csv` | Who gives to whom under the main plans (one row per transplant). |
| `output/figures/` | Figures used in the report and slides. |
| `logs/` | Console logs of the runs that produced `output/results.json`. |
| `docs/` | Final report and presentation slides. |

`run_experiments.py` also writes `output/compatibility_graph_arcs.csv` (all 17,373 feasible donor-patient pairings). It is left out here because it is a direct transformation of the course dataset.

## Model in brief

* **Graph.** The donor of pair j can give to the patient of pair i (i different from j) when the blood groups allow it:
  O donors give to anyone, AB patients receive from anyone, otherwise the groups must match.
* **Match quality (equity).** HLA score (100, 85, 70, 55, 40, 25, 10 for 0 to 6 mismatches, comparing the six loci
  A1, A2, B1, B2, DR1, DR2 position by position) plus an age score of 50 minus 1.25 per year of age difference
  (zero beyond 40 years). Range 10 to 150.
* **Crossmatch.** A pairing passes with probability 1 minus the patient's cPRA/100 (the dataset's definition of cPRA).
  The tier rates in the Read Me sheet (95, 55 and 10 percent) are used as a robustness check.
* **Cycles.** Every directed 2-cycle and 3-cycle is enumerated (4,137 and 224,125). A cycle goes ahead only if all of
  its crossmatches pass, so its value is its size times the product of its arc probabilities.
* **Integer program.** Choose cycles (binary) so that each pair is in at most one chosen cycle.
* **Proposed rule (fair-share matching).**
  1. E* = the most expected transplants any plan can deliver; each priority group's best case alone.
  2. theta* = the largest share theta such that the highly sensitized (cPRA 80 or more) and the urgent (score 4 or 5)
     both receive at least theta of their best case, while total expected transplants stay at least 95 percent of E*
     (the guardrail, delta = 0.05).
  3. Keep 90 percent of that fair share as a floor for each group (retain = 0.9) and, among plans meeting the
     guardrail and both floors, maximize expected priority points: 1 per transplant, plus 1.25 for a sensitized
     recipient, up to 0.75 for urgency, 0.01 per month waited and up to 0.5 for match quality (anchored on the
     Canadian Blood Services KPD point scale).

## Reproducibility and checks

Monte Carlo draws use fixed seeds (4000 for single-run simulations, 10000 onward for the crossmatch worlds, 2026 for
sub-pools). Equally good plans are resolved by a tiny tie-breaker so that ties are broken consistently, and Gurobi
stops within a relative gap of 1e-5. The code refuses to score an infeasible plan (a pair in two chosen exchanges, or a
pairing outside the compatibility graph).

## Team

OMIS 4000 A (Prescriptive Analytics), Final Project Group 8, Schulich School of Business, York University, Fall 2026. Instructor: Utkarsh Verma.

* Md Zihan Khan Majlish (model and code)
* Khadija
* Debjyoti Bala Bivu
