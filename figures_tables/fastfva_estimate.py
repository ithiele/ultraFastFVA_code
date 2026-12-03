"""The fastFVA comparison of the ultraFastFVA paper: estimated time of a complete fastFVA of Harvey from a sample.

1. What is this for? To recompute the fastFVA estimate in the Results from the logs of the sample run, and to set it
   beside the CPU time of ultraFastFVA on the same model.
2. Why this way? A complete fastFVA of Harvey was not run, as it would take days. fastFVA (COBRA Toolbox, cplexFVA
   with one timing line per LP added, CPLEX 12.9) minimised and maximised 20 random reactions on one worker, once
   with its default settings (dual simplex) and once with the primal simplex algorithm and presolve off after the
   first solve. The mean time per LP is extrapolated to the 159,878 LPs of Harvey. Two of the 40 default LPs took 94%
   of the time, so the share of such slow LPs is uncertain. Its 95% interval (Clopper-Pearson, 2 of 40) gives the
   range. CPU hours are compared, as the parallel speed-up of fastFVA was not measured.
3. What does it depend on? numpy and scipy (scipy.stats.beta).
4. What are we assuming? 40 LPs cannot pin down the tail of slow LPs. The sampled LPs are not consecutive in the
   model order, so the warm start of fastFVA starts further from the optimum than in a complete run, which may
   overstate its cost. The ultraFastFVA CPU time is the sum of the LP times of the FVA of Harvey with the three
   reductions on eight workers (comparison/harvey_reductions).
5. How would we know it's working? It prints the numbers of the Results and asserts them.

Usage: python fastfva_estimate.py <results folder>
"""
import json, re, sys
import numpy as np
from scipy.stats import beta

ROOT = sys.argv[1]
N_LP = 2 * 79939   # all minimisations and maximisations of Harvey, as fastFVA solves them


def lp_times(f):
    return np.array([float(x) for x in re.findall(r"LPTIME round=\d rxn=\d+ s=([\d.]+)", open(f).read())])


d = lp_times(f"{ROOT}/fastfva_sample/run.log"); p = lp_times(f"{ROOT}/fastfva_sample/run_cplex_primal.log")
assert len(d) == len(p) == 40
cpu = lambda mean_s: N_LP * mean_s / 3600
slow = np.sort(d)[-2:]; fast = np.sort(d)[:-2]
lo, hi = beta.ppf(0.025, 2, 39), beta.ppf(0.975, 3, 38)            # Clopper-Pearson, 2 slow LPs of 40
rng = [cpu(q * slow.mean() + (1 - q) * fast.mean()) for q in (lo, hi)]
t = [json.loads(l) for l in open(f"{ROOT}/comparison/harvey_reductions/timing.jsonl") if l.strip()][-1]
ufva_cpu_h = (t["pre"]["lp_s_total"] + t["full"]["lp_s_total"]) / 3600

print(f"fastFVA, default settings: 40 LPs in {d.sum():.1f} s, mean {d.mean():.2f} s per LP, two LPs {slow.sum() / d.sum():.0%} of the time")
print(f"  complete FVA of Harvey: about {cpu(d.mean()):.0f} CPU h (range {rng[0]:.0f} to {rng[1]:.0f} CPU h; slow-LP share {lo:.1%} to {hi:.1%})")
print(f"fastFVA, primal simplex: 40 LPs in {p.sum():.1f} s, mean {p.mean():.2f} s per LP, about {cpu(p.mean()):.0f} CPU h")
print(f"ultraFastFVA, Harvey with the three reductions on {t['workers']} workers: {ufva_cpu_h:.1f} CPU h of LP time, "
      f"{t['wall_s'] / 60:.1f} min elapsed")
print(f"ratio of CPU hours: {cpu(d.mean()) / ufva_cpu_h:.0f} (default fastFVA), {cpu(p.mean()) / ufva_cpu_h:.1f} (primal simplex fastFVA)")
assert round(d.sum(), 1) == 121.2 and round(d.mean(), 2) == 3.03 and round(cpu(d.mean())) == 135
assert round(cpu(p.mean())) == 11 and round(ufva_cpu_h, 1) == 3.6
