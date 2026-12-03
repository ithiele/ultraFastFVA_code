"""Supplementary Data S1 to S3 and Supplementary Tables S1 to S4 of the ultraFastFVA paper, from the results folder.

1. What is this for? To regenerate the supplementary data files and tables from the stored runs. No LP is solved.
2. Why this way? Every value is read from the fva_ranges.npz and timing.jsonl of the runs the paper reports, so the
   files cannot disagree with the text. Data S1 repeats the classification of fva_warm.py (its own functions and one
   Gurobi presolve of Harvey, about 0.4 s) and asserts the counts of Figure 1.
   - Data S1: the pipeline step at which each Harvey reaction was resolved.
   - Data S2: the minimum and maximum flux values of the six FVAs compared in Supplementary Figure S1.
   - Data S3: minimum and maximum flux of each reaction, for the nine models of Table 1 (mWBM_S5: first pass).
   - Table S1: reactions and LPs per pipeline step and solving time, for four FVAs of Harvey and PKU-Harvey.
   - Tables S2 to S4: PKU-Harvey with and without the reductions and the reuse of the Harvey FVA.
3. What does it depend on? numpy, scipy, gurobipy (Data S1 only) and src/fva_warm.py.
4. What are we assuming? The results folder has the layout of make_results_bundle.py, and the Harvey model file is the
   one of Supplementary Data S4. Flux values are compared by position, never by reaction name (Harvey uses 726
   reaction names twice).
5. How would we know it's working? The asserts pass (they hold the numbers printed in the paper), and each CSV file
   has one row per reaction of its model.

Usage: python make_supplementary.py <results folder> <Harvey model .mat> <output folder>
"""
import csv, gzip, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT, HARVEY, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
L = lambda p: np.load(p + "/fva_ranges.npz", allow_pickle=True)
fmt = lambda x: "" if not np.isfinite(x) else repr(float(x))
last = lambda p: json.loads(open(p + "/timing.jsonl").read().strip().split("\n")[-1])
N = 79939

# ---- Data S3: flux ranges of the Table 1 runs ------------------------------------------------------------------------
MODELS = ["Harvey", "PKU-Harvey", "FBIP_D0026", "FBIP_D0061", "FBIP_D0420", "ERR525696", "ERR525947", "ERR525858", "mWBM_S5"]
for name in MODELS:
    d = f"{ROOT}/table1/{name}"
    z = np.load(d + ("/fva_ranges_firstpass_2026-11-07.npz" if name == "mWBM_S5" else "/fva_ranges.npz"), allow_pickle=True)
    nan = int(np.isnan(z["fmin"]).sum() + np.isnan(z["fmax"]).sum())
    if name != "mWBM_S5":
        assert nan == last(d)["unresolved"], (name, nan)
    out = f"{OUT}/Data_S3_flux_ranges_{name}{'_first_pass' if name == 'mWBM_S5' else ''}.csv.gz"
    with gzip.open(out, "wt", newline="") as h:
        w = csv.writer(h); w.writerow(["reaction", "minimum_flux", "maximum_flux"])
        for r, a, b in zip(z["rxns"], z["fmin"], z["fmax"]): w.writerow([str(r), fmt(a), fmt(b)])
    print("Data S3", name, len(z["rxns"]), "reactions,", nan, "minimum or maximum flux values not determined")

# ---- Data S1: pipeline step of each Harvey reaction ------------------------------------------------------------------
os.environ["FVA_MODEL"] = os.path.abspath(HARVEY)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from fva_warm import load_problem, presolved, expr_map, lp_map, blocked   # noqa: E402
S, C, ds, lb, ub, rxns = load_problem(); n = len(lb)
g, v, pre, keep = presolved(S, C, ds, lb, ub, rxns)
sidx = np.array(sorted(keep)); eff_lb, eff_ub = lb.copy(), ub.copy()
for i in sidx: eff_lb[i], eff_ub[i] = keep[i].LB, keep[i].UB
targets = eff_lb < eff_ub; surv = np.zeros(n, bool); surv[sidx] = True
E, c, ok = expr_map(S, surv, np.where(eff_lb == eff_ub, eff_lb, np.nan)); in_pre = surv | ok
rep, a, _ = lp_map(S, 4 * ~targets + 2 * surv + in_pre)
Z = blocked(S, C, ds, eff_lb, eff_ub); zr = rep[Z & (rep >= 0)]; Z[zr] = True
derived = targets & (rep != np.arange(n)); need = targets & ~derived
r_ = rep[derived]; need[r_[r_ >= 0]] |= targets[r_[r_ >= 0]]
const = need & ~surv & ok & (np.diff(E.indptr) == 0); lp = need & ~const & ~Z
step = np.full(n, "", dtype=object)
step[~targets] = "equal bounds, no LP"
step[derived & (rep >= 0)] = "structural reduction, tied to a representative reaction, no LP"
step[derived & (rep < 0)] = "structural reduction, forced to zero by S, no LP"
step[const] = "substitution, constant expression, no LP"
step[need & Z & ~const] = "bounds reduction, forced to zero by the bounds, no LP"
step[lp & surv] = "LP on the presolved model, kept by the presolve"
step[lp & ~surv & ok] = "LP on the presolved model, by substitution"
step[lp & ~in_pre] = "LP on the full model"
cnt = {k: int((step == k).sum()) for k in sorted(set(step))}
no_lp = sum(v for k, v in cnt.items() if k.endswith("no LP") and not k.startswith("equal"))
assert "" not in cnt, "a reaction without a step"
assert cnt["equal bounds, no LP"] == 1433 and no_lp == 36793 and int(lp.sum()) == 41713 and int((lp & ~in_pre).sum()) == 277, (cnt, no_lp)
assert pre.NumConstrs == 15544 and pre.NumVars == 37292 and g.NumConstrs == 134891, (pre.NumConstrs, pre.NumVars, g.NumConstrs)
zf = L(f"{ROOT}/comparison/harvey_reductions")
assert [str(x) for x in zf["rxns"]] == [str(x) for x in rxns]
with gzip.open(f"{OUT}/Data_S1_harvey_pipeline_step_per_reaction.csv.gz", "wt", newline="") as h:
    w = csv.writer(h); w.writerow(["reaction", "step", "representative_reaction", "ratio_to_representative", "minimum_flux", "maximum_flux"])
    for j in range(n):
        tied = derived[j] and rep[j] >= 0
        w.writerow([str(rxns[j]), step[j], str(rxns[rep[j]]) if tied else "", repr(float(a[j])) if tied else "",
                    fmt(zf["fmin"][j]), fmt(zf["fmax"][j])])
counts = dict(cnt, no_lp_after_equal_bounds=no_lp, lp_reactions=int(lp.sum()), presolved_rows=pre.NumConstrs,
              presolved_columns=pre.NumVars, full_rows=g.NumConstrs)
json.dump(counts, open(f"{OUT}/harvey_pipeline_counts.json", "w"), indent=1)
print("Data S1", json.dumps(counts))

# ---- Data S2: flux values of the six FVAs of Supplementary Figure S1 -------------------------------------------------
R3 = ["harvey_reference_1", "harvey_reference_2", "harvey_reductions", "pku_reference", "pku_reductions", "pku_reductions_reuse"]
Z3 = {k: L(f"{ROOT}/comparison/{k}") for k in R3}
names = [str(x) for x in Z3["harvey_reference_1"]["rxns"]]
for k, z in Z3.items(): assert [str(x) for x in z["rxns"]] == names, k
with gzip.open(f"{OUT}/Data_S2_figure_S1_flux_values.csv.gz", "wt", newline="") as h:
    w = csv.writer(h); w.writerow(["reaction"] + [f"{k}_{e}" for k in R3 for e in ("minimum_flux", "maximum_flux")])
    for j in range(len(names)):
        w.writerow([names[j]] + [fmt(Z3[k][e][j]) for k in R3 for e in ("fmin", "fmax")])
for lab, (x, y) in {"Harvey reductions": ("harvey_reductions", "harvey_reference_1"),
                    "PKU reductions": ("pku_reductions", "pku_reference"),
                    "PKU reductions and reuse": ("pku_reductions_reuse", "pku_reference"),
                    "two reference FVAs": ("harvey_reference_1", "harvey_reference_2")}.items():
    A = np.concatenate([Z3[x]["fmin"], Z3[x]["fmax"]]); B = np.concatenate([Z3[y]["fmin"], Z3[y]["fmax"]]); m = np.isfinite(A) & np.isfinite(B)
    d = np.abs(A[m] - B[m])
    print(f"Data S2 {lab}: largest difference {d.max():.2e}, within 1e-6 {(d <= 1e-6).mean():.4f}, "
          f"equal {(d == 0).mean():.3f}, within 1e-12 {(d <= 1e-12).mean():.3f}, not determined {int((~m).sum())}")

# ---- Supplementary Table S1: reactions and LPs per step, four FVAs ----------------------------------------------------
RUNS = [("harvey_reference_1", r"Harvey\\without reductions or reuse\\(reference FVA)"),
        ("harvey_reductions", r"Harvey\\with the three reductions"),
        ("pku_reference", r"PKU-Harvey\\without reductions or reuse\\(reference FVA)"),
        ("pku_reductions_reuse", r"PKU-Harvey\\with the three reductions\\and reuse of the Harvey FVA")]
cols = []
for k, _ in RUNS:
    t = last(f"{ROOT}/comparison/{k}"); p, f = t["pre"], t["full"]; m = t.get("maps") or {}
    wanted = m.get("wanted", (p["directions"] + f["directions"]) // 2)
    mapped = bool(m) and not t.get("no_map")
    reduced = wanted - m["lp_reactions"] if mapped else 0
    on_pre, on_full = (m["lp_on_presolved"], m["lp_on_full"]) if mapped else (p["directions"] // 2, f["directions"] // 2)
    lps = 2 * (on_pre + on_full); solved = p["lps"] + f["lps"]
    skipped = (lps - p["directions"] - f["directions"]) + p["closed_without_lp"] + f["closed_without_lp"]
    assert solved + skipped == lps and N - wanted + reduced + on_pre + on_full == N, k
    cols.append(dict(workers=t["workers"], equal=N - wanted, reduced=reduced, on_pre=on_pre, on_full=on_full,
                     lps=lps, skipped=skipped, solved=solved, open=t["unresolved"], wall=t["wall_s"]))
assert cols[1]["reduced"] == 36793 and cols[1]["on_pre"] == 41436 and cols[1]["on_full"] == 277


def hm(s):
    m = int(round(s / 60))
    return f"{m // 60}\\,h {m % 60}\\,min" if m >= 60 else f"{int(s // 60)}\\,min {int(round(s % 60))}\\,s"


f = lambda x: f"{x:,}"
rows = [("Workers", "workers", str), ("Reactions with equal bounds (no LP)", "equal", f),
        ("Reactions determined by the three reductions (no LP)", "reduced", f),
        ("Reactions solved on the presolved model", "on_pre", f), ("Reactions solved on the full model", "on_full", f),
        ("LPs to be determined (minimisations and maximisations)", "lps", f),
        ("LPs skipped (step d, and in the last column also by reuse)", "skipped", f), ("LPs solved", "solved", f),
        ("Minimum or maximum flux values not determined", "open", f), ("Solving time", "wall", hm)]
head = " & ".join(r"\begin{tabular}[b]{@{}r@{}}" + lab + r"\end{tabular}" for _, lab in RUNS)
body = "\n".join(f"{lab} & " + " & ".join(fn(c[k]) for c in cols) + r" \\" for lab, k, fn in rows)

# ---- Supplementary Tables S2 to S4: PKU-Harvey with reuse --------------------------------------------------------------
A, B = Z3["pku_reductions_reuse"], Z3["pku_reference"]
st = []
for e in ("fmin", "fmax"):
    d = np.abs(A[e] - B[e]); big = d > 1e-6
    st.append(dict(le6=int((d <= 1e-6).sum()), le3=int((d <= 1e-3).sum()), n_big=int(big.sum()),
                   min_abs=float(np.abs(B[e][big]).min()), med_abs=float(np.median(np.abs(B[e][big]))),
                   max_rel=float((d[big] / np.abs(B[e][big])).max())))
assert (st[0]["le6"], st[1]["le6"], st[0]["n_big"], st[1]["n_big"]) == (79847, 79532, 92, 407), st
T = {k: last(f"{ROOT}/comparison/{k}") for k in ("pku_reference", "pku_reductions", "pku_reductions_reuse")}
tm = {k: (t["wall_s"], t["workers"], t["pre"]["lps"] + t["full"]["lps"]) for k, t in T.items()}
assert {t["workers"] for t in T.values()} == {8}
pc = lambda k: f"{k:,} ({100 * k / N:.1f}\\%)"
sci = lambda x: f"${x:.1e}".replace("e-0", r"\times10^{-") + "}$"

tex = rf"""% Supplementary Tables S1 to S4 of the ultraFastFVA paper, written by figures_tables/make_supplementary.py from the
% results folder. Needs booktabs. Do not edit by hand: change the script and run it again.

\begin{{table*}}[!ht]
\centering
\caption{{Reactions and LPs per step of the pipeline, and solving time, for four FVAs of Harvey and PKU-Harvey (79,939
reactions each). The four FVAs differ in the accelerations used. The reference FVAs used neither the three reductions
(bounds reduction, structural reduction, and substitution) nor the reuse of a previous FVA. All four FVAs used the
presolved model and skipping (step d). Each reaction requires two LPs, its minimisation and its maximisation. The
reference FVA of Harvey was performed on four workers, so its solving time is not directly comparable with the other
three FVAs, which were performed on eight workers.}}
\label{{tab:s_steps}}
\small
\begin{{tabular}}{{lrrrr}}
\toprule
 & {head} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{table}}[!ht]
\centering
\caption{{Solving time of the FVA of PKU-Harvey (79,939 reactions) on eight workers, without and with the three
reductions and the reuse of the stored Harvey flux vectors. In all three FVAs, every minimum and maximum flux value
was determined.}}
\label{{tab:s_pku_time}}
\begin{{tabular}}{{lrr}}
\toprule
FVA & Solving time & LPs solved \\
\midrule
Without reductions or reuse (reference FVA) & {hm(tm['pku_reference'][0])} & {tm['pku_reference'][2]:,} \\
With the three reductions & {hm(tm['pku_reductions'][0])} & {tm['pku_reductions'][2]:,} \\
With the three reductions and reuse & {hm(tm['pku_reductions_reuse'][0])} & {tm['pku_reductions_reuse'][2]:,} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[!ht]
\centering
\caption{{Agreement of the flux ranges of PKU-Harvey computed with the three reductions and the reuse of the stored
Harvey flux vectors with those of the reference FVA. Number (and share) of the 79,939 minimum and maximum flux values
whose absolute difference is within the threshold.}}
\label{{tab:s_pku_reuse}}
\begin{{tabular}}{{lrr}}
\toprule
 & Minimum flux & Maximum flux \\
\midrule
Difference $\leq 10^{{-6}}$ & {pc(st[0]['le6'])} & {pc(st[1]['le6'])} \\
Difference $\leq 10^{{-3}}$ & {pc(st[0]['le3'])} & {pc(st[1]['le3'])} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[!ht]
\centering
\caption{{The minimum and maximum flux values of Supplementary Table~S3 with an absolute difference larger than
$10^{{-6}}$. None of these flux values is close to zero, and the relative differences are of the order of the feasibility
tolerance.}}
\label{{tab:s_pku_large}}
\begin{{tabular}}{{lrr}}
\toprule
 & Minimum flux & Maximum flux \\
\midrule
Flux values with a difference $> 10^{{-6}}$ & {st[0]['n_big']} & {st[1]['n_big']} \\
Smallest absolute flux value & {st[0]['min_abs']:.3g} & {st[1]['min_abs']:.3g} \\
Median absolute flux value & {st[0]['med_abs']:,.0f} & {st[1]['med_abs']:,.0f} \\
Largest relative difference & {sci(st[0]['max_rel'])} & {sci(st[1]['max_rel'])} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
open(f"{OUT}/supplementary_tables.tex", "w").write(tex)
json.dump(dict(steps=cols, pku_time=tm, pku_agreement=st), open(f"{OUT}/supplementary_tables.json", "w"), indent=1)
print("written", sorted(os.listdir(OUT)))
