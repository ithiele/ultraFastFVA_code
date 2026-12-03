#!/usr/bin/env python3
"""Rough time estimate for a full FVA on a model, from the map counts and a small random sample of LPs. See README.md.

1. What is this for? To say whether a full FVA on a new model is worth starting, before starting it.
2. Why this way? Estimate = FBAs after the maps x (1 - skipped during the run) x mean seconds per LP in a random sample.
   A sample costs minutes, and the counts come from the maps a real run would use. Timing the first LPs of a run was
   rejected because they are not a random sample. A single range was rejected too: a sample that caught a slow LP has
   a mean near the true one (figure / 2 to figure x 2), but one that caught none only gives a low end (figure to
   figure x MEAN_OVER_MEDIAN).
3. Depends on: the Python standard library only, and the output of hm_counts.py and `fva_warm.py --rxns`.
4. Assumptions / risks: SKIP, LOAD and MEAN_OVER_MEDIAN were measured on Harvey and carried over to other models. A
   sample of 20 reactions is small, and one LP can dominate its mean. Only small-model LPs are timed, so full-model
   LPs and the full model's cold start are not included: ERR525858's cold start took 36 min, and mWBM_S5's exceeded
   600 s. Retries of wrongly infeasible LPs are not included either. It estimates time, not whether the run will solve.
5. How would we know it's working? figures_tables/check_estimates.py recomputes the estimates of Table 1 of the paper
   from the stored runs. Where a finished run exists, its real time is printed beside the estimate.

Usage: estimate_time.py <model dir> [--sample sample20b] [--workers 16]
       <model dir> holds counts_rel.log or counts.log (hm_counts.py), <sample>/timing.jsonl (fva_warm.py --rxns) and, if run, full/.
"""
import argparse, json, os, sys

SKIP = 0.40              # directions closed during the run without an LP; Harvey: 36-45%
LOAD = 1.2               # wall time on N workers = CPU time / N x LOAD; measured on harvey_maps
MEAN_OVER_MEDIAN = 11    # mean / median LP time on harvey_maps, for samples that caught no slow LP
SLOW_LP = 10             # a sample "caught a slow LP" when its longest LP is at least this many times its median


def last_json(path):
    with open(path) as f:
        return json.loads(f.read().strip().split("\n")[-1])


def estimate(lp_reactions, sample_lps, sample_s, median_s, max_s, workers):
    """All times in hours; the range rule is in the docstring."""
    if sample_lps == 0:
        raise ValueError("the sample has no small-model LPs, so it gives no time per LP")
    fbas = 2 * lp_reactions
    mean = sample_s / sample_lps
    central = fbas * (1 - SKIP) * mean / 3600
    slow = max_s >= SLOW_LP * median_s
    lo, hi = (central / 2, central * 2) if slow else (central, central * MEAN_OVER_MEDIAN)
    wall = LOAD / workers
    return dict(fbas=fbas, mean_s=mean, caught_slow_lp=slow, cpu_h=central, cpu_h_low=lo, cpu_h_high=hi,
                wall_h=central * wall, wall_h_low=lo * wall, wall_h_high=hi * wall)


def hm(h):
    return f"{h * 60:.0f} min" if h < 1 else f"{h:.1f} h"


def for_dir(d, sample, workers):
    c = last_json(os.path.join(d, "counts_rel.log" if os.path.exists(os.path.join(d, "counts_rel.log")) else "counts.log"))
    p = last_json(os.path.join(d, sample, "timing.jsonl"))["pre"]
    return c, p, estimate(c["lp"], p["lps"], p["lp_s_total"], p["lp_s_median"], p["lp_s_max"], workers)


def actual(d):
    p = os.path.join(d, "full", "timing.jsonl")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        r = [json.loads(l) for l in f if l.strip()]
    return dict(first_h=r[0]["wall_s"] / 3600, total_h=sum(x["wall_s"] for x in r) / 3600, open=r[-1]["unresolved"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Rough time estimate for a full FVA; see the docstring.")
    a.add_argument("dir", nargs="?"); a.add_argument("--sample", default="sample20b"); a.add_argument("--workers", type=int, default=16)
    x = a.parse_args()
    if not x.dir:
        a.error("give a model directory")
    p0 = last_json(os.path.join(x.dir, x.sample, "timing.jsonl"))["pre"]
    if p0["lps"] == 0:                         # nothing to time: report it instead of failing on a division by zero
        print(f"{os.path.basename(x.dir.rstrip('/'))}: the sample solved no LP, so there is no estimate. The model is "
              "probably infeasible with these bounds; confirm with `ultrafastfva.py check <model file>`, which tries "
              "several solver settings.")
        sys.exit(3)
    c, p, e = for_dir(x.dir, x.sample, x.workers)
    print(f"{os.path.basename(x.dir.rstrip('/'))}: {c['n']:,} reactions, {c['lp']:,} left after the maps, {e['fbas']:,} FBAs before skipping")
    print(f"  sample: {p['lps']} LPs, mean {e['mean_s']:.3g} s, median {p['lp_s_median']:.3g} s, longest {p['lp_s_max']:.3g} s; slow LP caught: {'yes' if e['caught_slow_lp'] else 'no'}")
    print(f"  CPU: about {e['cpu_h']:,.1f} h, range {e['cpu_h_low']:,.1f} to {e['cpu_h_high']:,.1f} h")
    print(f"  on {x.workers} workers: about {hm(e['wall_h'])}, range {hm(e['wall_h_low'])} to {hm(e['wall_h_high'])}, small-model LPs only")
    r = actual(x.dir)
    if r:
        print(f"  actual: first pass {hm(r['first_h'])}, all passes {hm(r['total_h'])}, {r['open']} directions open")
