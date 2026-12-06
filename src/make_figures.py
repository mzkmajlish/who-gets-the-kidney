"""
make_figures.py - the report and slide figures, drawn from output/results.json.

    python src/make_figures.py            writes PNG files to output/figures/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
FIG = OUT / "figures"

# reference palette (validated categorical order) and chart ink
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                                           "#e87ba4", "#008300", "#4a3aa7", "#e34948")
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
# one meaning per colour across the report: blue = maximum expected transplants, orange = the proposed rule,
# violet = highly sensitized patients, aqua = urgent patients; light tints = the same plan's second match run
SENS, URG = VIOLET, AQUA
BLUE_LIGHT, BLUE_DARK, ORANGE_LIGHT = "#86b6ef", "#1c5cab", "#f5b39a"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 9.5, "axes.labelcolor": INK2, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "legend.frameon": False,
    "legend.fontsize": 9, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 220,
})

NICE = {
    "naive_max_cardinality": "Plan on paper (ignores crossmatch risk)",
    "greedy": "Greedy (best exchange first)",
    "efficiency_two_way_only": "Max expected, two-way only",
    "efficiency": "Max expected transplants",
    "equity": "Max expected quality",
    "points_cbs": "Canadian points (CBS)",
    "points_optn": "US points (OPTN)",
    "points_ours_only": "Our points, no floors",
    "strict_priority": "Strict priority (sensitized first)",
    "proposed": "Proposed: fair-share matching",
}


def load():
    return json.loads((OUT / "results.json").read_text())


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bench_map(R, key="benchmarks"):
    return {r["rule"]: r for r in R[key]}


# ---------------------------------------------------------------------------- figure 1
def fig_access(R):
    g = R["graph"]["smooth"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [3, 4]})
    for ax, (cats, key_a, key_e, title, counts) in zip(axes, [
        (["Low", "Medium", "High"], "abo_donors_by_tier", "expected_donors_by_tier", "By sensitization (PRA tier)",
         g["patient_counts"]["tier"]),
        (["O", "A", "B", "AB"], "abo_donors_by_blood", "expected_donors_by_blood", "By patient blood group",
         g["patient_counts"]["blood"]),
    ]):
        a = [g[key_a][c] for c in cats]; e = [g[key_e][c] for c in cats]
        x = np.arange(len(cats)); w = 0.36
        b1 = ax.bar(x - w / 2 - 0.01, a, w, color=BLUE_LIGHT, label="blood-group compatible donors")
        b2 = ax.bar(x + w / 2 + 0.01, e, w, color=BLUE_DARK, label="expected to also pass the crossmatch")
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}", ha="center",
                        va="bottom", fontsize=8.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n(n = {counts[c]})" for c in cats])
        ax.set_ylim(0, 215); ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("donors per patient (average)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig1_donor_access.png")


# ---------------------------------------------------------------------------- figure 2
def fig_benchmarks(R):
    B = bench_map(R)
    order = ["naive_max_cardinality", "greedy", "efficiency_two_way_only", "efficiency", "equity", "points_cbs",
             "points_optn", "points_ours_only", "strict_priority", "proposed"]
    labels = [NICE[k] for k in order][::-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.8), sharey=True, gridspec_kw={"wspace": 0.12})
    panels = [("exp_transplants", "Expected transplants\n(all 200 patients)", 70),
              ("exp_high_pra", "Expected transplants,\nhighly sensitized (38)", 4.6),
              ("exp_urgent", "Expected transplants,\nurgent (53)", 26)]
    y = np.arange(len(order))
    for ax, (key, title, xmax) in zip(axes, panels):
        vals = [B[k][key] for k in order][::-1]
        cols = [ORANGE if k == "proposed" else BLUE for k in order][::-1]
        ax.barh(y, vals, height=0.56, color=cols)
        fmt = "{:.2f}" if key == "exp_high_pra" else "{:.1f}"
        for yi, v in zip(y, vals):
            ax.text(v + xmax * 0.015, yi, fmt.format(v), va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, xmax); ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y); axes[0].set_yticklabels(labels, fontsize=8.5)
    save(fig, "fig2_benchmarks.png")


# ---------------------------------------------------------------------------- figure 3
def fig_frontiers(R):
    B = bench_map(R)
    F = R["frontiers"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    marks = [("efficiency", "max expected", INK2, "s", 6), ("points_cbs", "CBS points", INK2, "D", 5.5),
             ("points_optn", "OPTN points", INK2, "^", 6), ("strict_priority", "strict priority", INK2, "v", 6.5),
             ("proposed", "proposed", ORANGE, "o", 8.5)]
    for ax, (grp, key, xlab, xlim) in zip(axes, [
            ("high_pra", "exp_high_pra", "expected transplants, highly sensitized patients", (1.4, 4.25)),
            ("urgent", "exp_urgent", "expected transplants, urgent patients", (9.5, 24.5))]):
        pts = sorted(F[grp], key=lambda r: r[key])
        ax.plot([p[key] for p in pts], [p["exp_transplants"] for p in pts], "-", color=BLUE, lw=2, zorder=2,
                label="frontier (most volume possible)")
        ax.plot([p[key] for p in pts], [p["exp_transplants"] for p in pts], "o", color=BLUE, ms=4.5, zorder=3,
                mec="white", mew=1.2)
        for k, lab, c, m, ms in marks:
            r = B[k]
            ax.plot(r[key], r["exp_transplants"], m, color=c, ms=ms, mec="white", mew=1.4, zorder=5 if k == "proposed" else 4,
                    label=lab, ls="none")
        r = B["proposed"]
        ax.annotate("proposed", (r[key], r["exp_transplants"]), xytext=(0, -16), textcoords="offset points",
                    fontsize=8.5, color=INK, ha="center")
        ax.set_xlabel(xlab); ax.set_ylim(15, 66); ax.set_xlim(*xlim)
    axes[0].set_ylabel("expected transplants, all patients")
    axes[0].set_title("Volume vs. highly sensitized patients")
    axes[1].set_title("Volume vs. urgent patients")
    h, l = axes[0].get_legend_handles_labels()
    keep = [i for i, t in enumerate(l) if t]
    fig.legend([h[i] for i in keep], [l[i] for i in keep], loc="lower center", ncol=6, fontsize=8.2,
               bbox_to_anchor=(0.5, -0.07), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig3_frontiers.png")


# ---------------------------------------------------------------------------- figure 4
def fig_guardrail(R):
    D = sorted(R["delta_sweep"], key=lambda r: r["delta"])
    ih, iu = R["reference"]["ideal_high_pra"], R["reference"]["ideal_urgent"]
    x = [100 * r["delta"] for r in D]
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    ax.plot(x, [100 * r["exp_high_pra"] / ih for r in D], "-o", color=SENS, lw=2, ms=5, mec="white", mew=1.2,
            label="highly sensitized: share of their best case")
    ax.plot(x, [100 * r["exp_urgent"] / iu for r in D], "-o", color=URG, lw=2, ms=5, mec="white", mew=1.2,
            label="urgent: share of their best case")
    rho = R["proposed"]["retain"]
    ax.plot(x, [100 * rho * r["theta"] for r in D], "--", color=MUTED, lw=1.4,
            label=f"floor guaranteed to both groups ({100 * rho:.0f}% of the fair share)")
    ax.annotate("sensitized share sits on its floor:\nthe floor is what protects them", xy=(10, 100 * rho * D[[abs(v - 10) < 1e-9 for v in x].index(True)]["theta"]),
                xytext=(10.8, 45), fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    chosen = R["proposed"]["delta"] * 100
    ax.axvline(chosen, color=AXIS, lw=1)
    ax.text(chosen + 0.3, 97, f"chosen guardrail: {chosen:.0f}%", fontsize=8.5, color=INK2, va="top")
    ax.set_xlabel("volume the program agrees to give up (% of maximum expected transplants)")
    ax.set_ylabel("% of the group's best case")
    ax.set_ylim(0, 100); ax.set_xlim(-0.5, max(x) + 0.5)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("What each point of volume buys the priority groups")
    fig.tight_layout()
    save(fig, "fig4_guardrail.png")


# ---------------------------------------------------------------------------- figure 5
def fig_montecarlo(R):
    H = R["mc_histogram"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for k, c, lab in [("efficiency", BLUE, "max expected transplants"), ("proposed", ORANGE, "proposed")]:
        h = np.array(H[k], dtype=float); p = h / h.sum(); xs = np.arange(len(h))
        ax.plot(xs, 100 * p, "-", color=c, lw=2, label=lab)
        ax.fill_between(xs, 100 * p, color=c, alpha=0.10, lw=0)
        mean = (xs * p).sum()
        ax.axvline(mean, color=c, lw=1, ls=":")
    ax.set_xlim(30, 85); ax.set_ylim(0, None)
    ax.set_xlabel("transplants actually completed in one match run (20,000 simulated runs)")
    ax.set_ylabel("share of runs (%)")
    ax.legend(loc="upper right")
    ax.set_title("Crossmatch risk: the same plan delivers anywhere from about 50 to 70 transplants")
    fig.tight_layout()
    save(fig, "fig5_montecarlo.png")


# ---------------------------------------------------------------------------- figure 6
def fig_two_runs(R):
    T = R["two_runs"]
    f = lambda k: np.mean([t[k] for t in T])
    names = [("efficiency", "Max expected", BLUE, BLUE_LIGHT), ("proposed", "Proposed", ORANGE, ORANGE_LIGHT)]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [3.2, 1.25, 1.25], "wspace": 0.45})
    # panel A: total transplants over two runs, run 1 solid and run 2 as a lighter tint of the same plan colour
    ax = axes[0]
    y = np.arange(len(names))[::-1]
    for yi, (k, lab, c1, c2) in zip(y, names):
        a, b = f(f"{k}_run1_tx"), f(f"{k}_run2_tx")
        ax.barh(yi, a, height=0.5, color=c1)
        ax.barh(yi, b, height=0.5, left=a + 0.6, color=c2)
        ax.text(a / 2, yi, f"run 1: {a:.1f}", ha="center", va="center", fontsize=8, color="white")
        ax.text(a + 0.6 + b / 2, yi, f"{b:.1f}", ha="center", va="center", fontsize=8, color=INK)
        ax.text(a + b + 2.0, yi, f"{a + b:.1f}", va="center", fontsize=8.5, color=INK2, fontweight="bold")
    pi = f("perfect_info_tx")
    ax.axvline(pi, color=MUTED, ls="--", lw=1.2)
    ax.text(pi - 2, 0.5, f"perfect crossmatch\ninformation:\n{pi:.0f} in one run", ha="right", va="center",
            fontsize=8, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([n for _, n, _, _ in names]); ax.set_xlim(0, pi * 1.08)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("transplants completed (mean of simulated worlds)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Transplants over two runs\n(light shade: run 2)")
    # panels B and C: the two priority groups, each on its own scale
    pc = R["graph"]["smooth"]["patient_counts"]; n_h, n_u = pc["high_pra"], pc["urgent"]
    for ax, key, title in [(axes[1], "total_high_pra", f"Highly sensitized\n({n_h} patients)"),
                           (axes[2], "total_urgent", f"Urgent\n({n_u} patients)")]:
        vals = [f(f"{k}_{key}") for k, _, _, _ in names]
        xs = np.arange(2)
        ax.bar(xs, vals, 0.62, color=[c for _, _, c, _ in names])
        for xi, v in zip(xs, vals):
            ax.text(xi, v * 1.03, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.set_xticks(xs); ax.set_xticklabels(["Max\nexpected", "Proposed"], fontsize=8.5)
        ax.set_ylim(0, max(vals) * 1.3); ax.grid(axis="x", visible=False)
        ax.set_title(title)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.83, bottom=0.2)
    save(fig, "fig6_two_runs.png")


# ---------------------------------------------------------------------------- figure 7
def fig_subpools(R):
    S = R["subpools"]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    cost = [100 * (s["E_star"] - s["prop_E"]) / s["E_star"] for s in S]
    gain_h = [100 * (s["prop_EH"] - s["eff_EH"]) / max(s["eff_EH"], 1e-9) for s in S]
    gain_u = [100 * (s["prop_EU"] - s["eff_EU"]) / max(s["eff_EU"], 1e-9) for s in S]
    ax.scatter(cost, gain_h, s=36, color=SENS, edgecolor="white", linewidth=1.2, label="highly sensitized", zorder=3)
    ax.scatter(cost, gain_u, s=36, color=URG, edgecolor="white", linewidth=1.2, label="urgent", zorder=3)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xlabel("volume given up vs. the maximum (%)")
    ax.set_ylabel("gain in expected transplants\nvs. max-expected plan (%)")
    ax.legend(loc="upper left")
    ax.set_title(f"Same rule on {len(S)} random 150-pair pools")
    fig.tight_layout()
    save(fig, "fig7_subpools.png")


def main():
    R = load()
    for f in (fig_access, fig_benchmarks, fig_frontiers, fig_guardrail, fig_montecarlo, fig_two_runs, fig_subpools):
        try:
            f(R)
            print("ok", f.__name__)
        except KeyError as e:
            print("skipped", f.__name__, "(missing", e, ")")


if __name__ == "__main__":
    sys.exit(main())
