# Who Gets the Kidney? Fair-share matching for kidney paired donation

This is our final project for OMIS 4000 (Prescriptive Analytics) at the Schulich School of Business, Fall 2026. It won the final presentations, which were judged by people from industry.

Kidney paired donation is for patients who have a willing donor that doesn't match them. Pairs swap with each other: your donor gives to someone else's patient, and someone else's donor gives to you. Canada runs a match three times a year, and every time the program has to pick which two-way and three-way swaps to try.

Two things make that hard. A swap only goes ahead if every final crossmatch in it passes, and a lot of them fail, so a plan that looks huge on paper delivers far less. And the rule decides who actually gets a chance. Highly sensitized patients react to almost every donor and urgent patients can't wait, but both compete with everyone else for the same swaps.

We took the course's 200-pair pool, built every possible swap (228,262 of them) and used Python and Gurobi to test ten matching rules, including the point systems Canada and the US actually use. The rule we proposed, fair-share matching, gives both priority groups the same share of their best case and caps what that costs in total transplants.

## Results

Every rule we tested, on one match run. Fair-share matching is the orange bar.

![Expected transplants for all 200 patients, for highly sensitized patients and for urgent patients under each matching rule](output/figures/fig2_benchmarks.png)

Fair-share matching next to the plan that gets the most expected transplants:

| | Most expected transplants | Fair-share matching | Change |
|---|---|---|---|
| Expected transplants, everyone | 61.2 | 58.7 | -4.1% |
| Highly sensitized patients (cPRA 80+) | 1.64 | 2.27 | +38% |
| Urgent patients (urgency score 4 or 5) | 12.9 | 16.8 | +30% |
| Average match quality (10 to 150) | 61.6 | 67.6 | +5.9 points |
| Sensitized patients with a real chance (10% or more) | 6 | 11 | +5 |

What surprised us:

- Planning as if every test passes is a trap. That plan proposes 137 transplants, but only about 30 are expected to happen. Planning around the odds gets a plan of about the same size that delivers 61.
- The point systems used in practice barely help. Canada's CBS points and the US OPTN points stay within 1% of max volume, but sensitized patients only go from 1.64 to about 1.7 expected transplants. Strict priority gets them to their best case (4.05) but throws away 62% of all transplants.
- Forcing fairness backfires. A quota that puts all 38 sensitized patients into the plan drops their expected transplants to 1.10, and only 3 of them keep a real chance, because the plan fills up with swaps that will probably fail.
- The result holds up. Over two runs with re-matching (200 simulated worlds) the gap shrinks to 1.8 transplants (2.3%) and both groups keep their gains. In every robustness check, including other crossmatch rates, stricter group definitions and 12 random smaller pools, the cost stayed between 2.3% and 4.9% and both groups gained.

## How fair-share matching works

It goes one goal at a time, in three stages:

1. Work out the benchmarks: the most expected transplants any plan can get (61.2 per run) and each priority group's best case on its own (4.05 for sensitized patients, 23.7 for urgent ones).
2. Find the biggest share of their own best case that both groups can get at once while keeping at least 95% of max volume. That 5% is the guardrail. Here the share comes out to 62%.
3. Keep 90% of that share as a floor for each group, then pick the plan with the most priority points on Canada's own CBS scale, with a small bonus for match quality.

Each stage is an integer program with one yes/no variable per possible swap and one constraint per pair. Gurobi solves each one in a few seconds.

## Report and slides

- [Final report (PDF)](docs/Who_Gets_the_Kidney_Final_Report.pdf)
- [Presentation slides (PDF)](docs/Who_Gets_the_Kidney_Slides.pdf)

## Running it

The course dataset isn't in this repo (see [data/README.md](data/README.md)). Once it's in `data/`:

```
pip install -r requirements.txt
python src/quick_start.py          # fair-share matching vs. max expected transplants, about a minute
python src/run_experiments.py      # every experiment in the report, about half an hour with Gurobi
python src/make_figures.py         # figures, from output/results.json
python src/report_numbers.py       # every number quoted in the report, from output/results.json
```

You can also run one part at a time, for example `python src/run_experiments.py --sections bench,delta`. The sections are graph, bench, delta, retain, frontier, weights, tier, groups, subpools and rounds, and `--scenarios` sets how many simulated worlds `rounds` uses (200 by default). Each run merges into `output/results.json`.

The model has 228,262 binary variables, which is too big for Gurobi's free pip licence. Without an academic licence the code switches to the open-source HiGHS solver through SciPy, which works but is a lot slower. All of our results come from Gurobi 13.0.3 with an academic licence (Python 3.12, Windows 11), and the logs of those runs are in `logs/`.

## What's in here

| Path | What it is |
|---|---|
| `src/kpd_core.py` | Loads and checks the data, builds the compatibility graph (blood groups, HLA mismatches, age gap, match quality, crossmatch odds), lists the cycles, solves the cycle-selection model (Gurobi, or HiGHS as a fallback), checks that every plan is feasible and scores it. |
| `src/kpd_mechanisms.py` | All the matching rules: plan on paper, greedy, max expected transplants, max expected quality, CBS points, OPTN points, strict priority, the quota rule, and `fair_share_matching`. |
| `src/kpd_simulation.py` | Two match runs back to back with re-matching over simulated crossmatch results, plus the perfect-information bound. |
| `src/run_experiments.py` | Runs every experiment and writes `output/`. |
| `src/make_figures.py` | The seven figures in `output/figures/`. |
| `src/report_numbers.py` | Pulls every number quoted in the report and slides into `output/report_numbers.json`. |
| `src/facts.py` | The numbers used in our project outline (`output/facts.json`). |
| `src/quick_start.py` | Short demo. |
| `output/results.json` | Every number the experiments produced. |
| `output/benchmarks*.csv` | Scorecard for every rule (base crossmatch model and tier rates). |
| `output/sensitivity_*.csv`, `output/frontier_*.csv`, `output/robustness_*.csv`, `output/simulation_two_runs.csv` | Experiment tables. |
| `output/plans/plan_*.csv` | Who gives to whom under the main plans, one row per transplant. |
| `logs/` | Console logs from the runs behind `output/results.json`. |
| `docs/` | Final report and slides. |

`run_experiments.py` also writes `output/compatibility_graph_arcs.csv`, the full list of 17,373 donor-patient pairings. We left it out because it's basically the course dataset in another form.

## Model details

- Compatibility: the donor of pair j can give to the patient of pair i if the blood groups allow it. O donors can give to anyone, AB patients can take from anyone, otherwise the groups have to match.
- Match quality: an HLA score (100, 85, 70, 55, 40, 25 or 10 for 0 to 6 mismatches, comparing A1, A2, B1, B2, DR1 and DR2 position by position) plus an age score of 50 minus 1.25 per year of age gap (zero past 40 years), so it runs from 10 to 150.
- Crossmatch: a pairing passes with probability 1 minus the patient's cPRA/100. We also re-ran everything with the dataset's tier rates (95, 55 and 10 percent) as a robustness check.
- Cycles: every 2-cycle and 3-cycle is listed (4,137 and 224,125). A cycle only happens if all of its crossmatches pass, so it's worth its size times the product of its pass probabilities.
- Priority points (stage 3): 1 per transplant, plus 1.25 for a sensitized recipient, up to 0.75 for urgency, 0.01 per month waited and up to 0.5 for match quality, anchored on the Canadian Blood Services KPD scale.

The Monte Carlo runs use fixed seeds (4000 for single-run simulations, 10000 and up for the crossmatch worlds, 2026 for the sub-pools). Ties between equally good plans are broken the same way every time, and Gurobi stops at a relative gap of 1e-5. The code also refuses to score a plan that isn't feasible, like a pair in two swaps or a pairing that isn't in the graph.

## Team

Final project group 8, OMIS 4000 A, Schulich School of Business, York University, Fall 2026. Instructor: Utkarsh Verma.

- Md Zihan Khan Majlish (built the model and the code)
- Khadija
- Debjyoti Bala Bivu
