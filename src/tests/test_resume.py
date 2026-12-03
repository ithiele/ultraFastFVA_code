"""Test fva_warm.py's safety net on a tiny random network (80 reactions; seconds, a few MB of RAM).

1. reference run, 2 workers, to the end;
2. the same run stopped early (--limit 3), then damaged like a crash: a half-written index line and a
   half-written vector appended;
3. --resume of the damaged run must finish with the same ranges as the reference;
4. both must agree with a plain cold FVA (one LP per end, no skipping, no presolve);
5. starting a run in a used folder without --resume must refuse;
6. the maps (structural, substitution) give the same ranges as a run without them;
7. the substitution map moves removed reactions onto the presolved model;
8. --rxns: a subset gets exactly the cold-FVA ranges; unknown names stop the run;
9. --bound-map gives the cold-FVA ranges with fewer LPs;
10. --reuse under nested bounds (a knockout) matches a fresh run and the cold FVA, with fewer LPs;
11. --reuse under widened bounds reuses vectors only, and still matches the cold FVA;
12. --reuse on a changed network stops the run;
13. --no-vectors gives the same ranges, writes no vector files, and resumes;
14. --reuse-below (a run without the appended demands) together with --reuse (all demands open) on a model with one
    demand open matches a fresh run and the cold FVA, with fewer LPs; a tighter bound refuses --reuse-below.
"""
import json, os, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the src folder, where fva_warm.py is
OUT = os.path.join(HERE, "tests", "test_out", "resume")
ENV = dict(os.environ, FVA_WARM_TEST="1", FVA_WARM_OUT=OUT)


def fva(*a):
    r = subprocess.run([sys.executable, "fva_warm.py", *a], cwd=HERE, env=ENV, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    return r


shutil.rmtree(OUT, ignore_errors=True)
assert fva("--run", "ref", "--workers", "2").returncode == 0
assert fva("--run", "res", "--workers", "2", "--limit", "3").returncode == 0
# damage the presolved phase: with the substitution map every removed reaction of this network is solved there,
# so there is no full phase (the --no-map --no-expr run below exercises it); restore is the same code for both
ip = f"{OUT}/res/idx_pre_w0.jsonl"
open(ip, "a").write('{"t": "lp", "j": 3')                       # crash mid-line
with open(f"{OUT}/res/vec_pre_w0.f32", "ab") as f: f.write(b"\0" * 40)   # crash mid-vector
with open(f"{OUT}/res/dual_pre_w0.f32", "ab") as f: f.write(b"\0" * 12)
r = fva("--run", "res", "--workers", "2")
assert r.returncode != 0 and "--resume" in (r.stdout + r.stderr), "a used folder must refuse without --resume"
assert fva("--run", "res", "--resume", "--workers", "2").returncode == 0

A = np.load(f"{OUT}/ref/fva_ranges.npz"); B = np.load(f"{OUT}/res/fva_ranges.npz")
for k in ("fmin", "fmax"):
    assert not np.isnan(A[k]).any() and not np.isnan(B[k]).any(), "unresolved ends"
    assert np.allclose(A[k], B[k], atol=1e-7), f"resume changed {k}"

sys.path.insert(0, HERE); os.environ.update(ENV)
from fva_warm import load_problem, build, GRB
S, C, ds, lb, ub, rxns = load_problem()
g, v = build(S, C, ds, lb, ub, rxns, OutputFlag=0, Presolve=0)
cold = np.zeros((2, len(lb)))
for j in range(len(lb)):
    for side, sense in ((0, GRB.MAXIMIZE), (1, GRB.MINIMIZE)):
        g.setObjective(v[j], sense); g.optimize(); assert g.Status == 2; cold[side, j] = g.ObjVal
assert np.allclose(A["fmax"], cold[0], atol=1e-7) and np.allclose(A["fmin"], cold[1], atol=1e-7), "differs from cold FVA"

# 6. structural map: the map run (ref) skipped LPs, and gives the same ranges as a run without the map
assert fva("--run", "nomap", "--workers", "2", "--no-map", "--no-expr").returncode == 0
N = np.load(f"{OUT}/nomap/fva_ranges.npz")
for k in ("fmin", "fmax"):
    assert np.allclose(A[k], N[k], atol=1e-7), f"map changed {k}"
mi = json.loads(open(f"{OUT}/ref/timing.jsonl").readline())["maps"]
assert mi["tied"] > 0 and mi["forced_zero"] > 0 and mi["outside_own_bounds"] == 0, mi
der = np.flatnonzero(A["derived_from"] != np.arange(len(lb)))
lps = lambda run: sum(json.loads(l)["t"] == "lp" for f in __import__("glob").glob(f"{OUT}/{run}/idx_*") for l in open(f))
neg = [j for j in der if A["derived_ratio"][j] < 0 and A["fmax"][j] > A["fmin"][j] + 1e-9]
assert neg, "no derived reaction with a negative ratio and a non-zero range: the swap of ends is untested"
print(f"map: {mi}; {len(der)} derived ({len(neg)} with ratio < 0 and a real range, e.g. r{neg[0]}: "
      f"[{A['fmin'][neg[0]]:.3g}, {A['fmax'][neg[0]]:.3g}]); LPs with map {lps('ref')}, without {lps('nomap')}")

# 7. substitution map: removed reactions solved on the presolved model; the ranges equal the no-map run (checked above)
assert mi["removed_expressed"] > 0, mi
print(f"expr: {mi['removed_expressed']} of {mi['removed']} removed reactions solved on the presolved model; "
      f"LPs on presolved {mi['lp_on_presolved']}, on full {mi['lp_on_full']}")

# 8. --rxns: a subset gets exactly the cold-FVA ranges (a tied pair, a forced zero, a removed and a kept reaction)
pre_ok = A["on_presolved"]; surv = np.zeros(len(lb), bool); surv[A["survivors"]] = True
pick = sorted({81, 82, 41, int(np.flatnonzero(pre_ok & ~surv & (lb < ub))[0]), int(np.flatnonzero(surv & (lb < ub))[0])})
assert fva("--run", "sub", "--workers", "2", "--rxns", ",".join(f"r{j}" for j in pick)).returncode == 0
Sb = np.load(f"{OUT}/sub/fva_ranges.npz")
assert np.allclose(Sb["fmax"][pick], cold[0][pick], atol=1e-7) and np.allclose(Sb["fmin"][pick], cold[1][pick], atol=1e-7), "subset differs"
ms = json.loads(open(f"{OUT}/sub/timing.jsonl").readline())["maps"]
print(f"subset {pick}: matches cold FVA; {ms['lp_reactions']} reactions got LPs (of {ms['wanted']} wanted)")
r = fva("--run", "bad", "--rxns", "r1,nonsense")
assert r.returncode != 0 and "not in the model" in (r.stdout + r.stderr), "unknown reaction names must stop the run"

# 9. --bound-map: reactions the bounds force to zero get no LP; the ranges still equal the cold FVA. The test network
# gets a blocked chain: r83 irreversible, r84 forced <= 0 by its bounds, row r83 + r84 + r85 ... see test_problem
assert fva("--run", "bmap", "--workers", "2", "--bound-map").returncode == 0
Bm = np.load(f"{OUT}/bmap/fva_ranges.npz")
assert np.allclose(Bm["fmax"], cold[0], atol=1e-7) and np.allclose(Bm["fmin"], cold[1], atol=1e-7), "bound map changed ranges"
mb = json.loads(open(f"{OUT}/bmap/timing.jsonl").readline())["maps"]
assert mb["blocked_by_bounds"] > 0, mb
print(f"bound map: {mb['blocked_by_bounds']} reactions blocked by the bounds got no LP "
      f"({mb['lp_reactions']} LP reactions vs {mi['lp_reactions']} without); matches cold FVA")

# 10-12. --reuse (reuse.py): an earlier run on the same network, under changed bounds
def fva_env(extra, *a):
    r = subprocess.run([sys.executable, "fva_warm.py", *a], cwd=HERE, env=dict(ENV, **extra), capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    return r

def cold_fva(extra):
    saved = dict(os.environ); os.environ.update(extra)
    try:
        S2, C2, ds2, lb2, ub2, rx2 = load_problem()
    finally:
        os.environ.clear(); os.environ.update(saved)
    g2, v2 = build(S2, C2, ds2, lb2, ub2, rx2, OutputFlag=0, Presolve=0); out = np.zeros((2, len(lb2)))
    for j in range(len(lb2)):
        for side, sense in ((0, GRB.MAXIMIZE), (1, GRB.MINIMIZE)):
            g2.setObjective(v2[j], sense); g2.optimize(); assert g2.Status == 2; out[side, j] = g2.ObjVal
    return out

def lp_count(run):
    return sum(json.loads(l)["t"] == "lp" for f in __import__("glob").glob(f"{OUT}/{run}/idx_*") for l in open(f))

# 10. nested bounds, like a knockout: two reactions with a real range switched off
live = [j for j in range(len(lb)) if A["fmax"][j] - A["fmin"][j] > 1 and j < 80][:2]
ko = dict(FVA_WARM_TEST_ZERO=",".join(f"r{j}" for j in live))
assert fva_env(ko, "--run", "ko_fresh", "--workers", "2").returncode == 0
assert fva_env(ko, "--run", "ko_reuse", "--workers", "2", "--reuse", "ref").returncode == 0
cko = cold_fva(ko); K1 = np.load(f"{OUT}/ko_fresh/fva_ranges.npz"); K2 = np.load(f"{OUT}/ko_reuse/fva_ranges.npz")
for K in (K1, K2):
    assert np.allclose(K["fmax"], cko[0], atol=1e-6) and np.allclose(K["fmin"], cko[1], atol=1e-6), "knockout ranges differ from cold FVA"
ri = json.loads(open(f"{OUT}/ko_reuse/timing.jsonl").readline())["reuse"]
assert ri["nested"] and ri["ranges"] and ri["feasible"] > 0, ri
print(f"reuse, nested (knockout of {live}): matches fresh run and cold FVA; LPs {lp_count('ko_reuse')} with reuse vs "
      f"{lp_count('ko_fresh')} fresh; {ri['feasible']} of {ri['vectors']} old vectors still feasible, "
      f"{ri['single_point_ranges']} single-point ranges reused, ends closed {ri['closed_max']} max / {ri['closed_min']} min")

# 11. a widened bound: not nested, so only vectors are reused
wide = dict(FVA_WARM_TEST_WIDEN="r20")
assert fva_env(wide, "--run", "wide_reuse", "--workers", "2", "--reuse", "ref").returncode == 0
cw = cold_fva(wide); W = np.load(f"{OUT}/wide_reuse/fva_ranges.npz")
assert np.allclose(W["fmax"], cw[0], atol=1e-6) and np.allclose(W["fmin"], cw[1], atol=1e-6), "widened ranges differ from cold FVA"
wi = json.loads(open(f"{OUT}/wide_reuse/timing.jsonl").readline())["reuse"]
assert not wi["nested"] and not wi["ranges"] and wi["single_point_ranges"] == 0, wi
print(f"reuse, not nested: matches cold FVA; ranges not reused; {wi['feasible']} of {wi['vectors']} vectors reused")

# 12. a changed network: refused
r = fva_env(dict(FVA_WARM_TEST_NET="1"), "--run", "net_reuse", "--reuse", "ref")
assert r.returncode != 0 and "network changed" in (r.stdout + r.stderr), "a changed network must stop --reuse"
print("reuse, changed network: refused")

# 13. --no-vectors: same ranges, no vector files, and a stopped run resumes
assert fva("--run", "nv", "--workers", "2", "--no-duals", "--no-vectors", "--limit", "3").returncode == 0
assert fva("--run", "nv", "--workers", "2", "--no-duals", "--no-vectors", "--resume").returncode == 0
assert not any(f.startswith(("vec_", "dual_")) for f in os.listdir(f"{OUT}/nv")), "--no-vectors wrote vector files"
a_, b_ = np.load(f"{OUT}/ref/fva_ranges.npz", allow_pickle=True), np.load(f"{OUT}/nv/fva_ranges.npz", allow_pickle=True)
assert np.nanmax(np.abs(a_["fmax"] - b_["fmax"])) < 1e-6 and np.nanmax(np.abs(a_["fmin"] - b_["fmin"])) < 1e-6, "--no-vectors changed the ranges"
assert fva("--run", "nv2", "--no-vectors").returncode != 0, "--no-vectors without --no-duals must refuse"
print("no vectors: matches reference, resume works, no vector files")

# 14. --reuse-below: 'ref' has no demands; dm_all has 3 demands open; dm1 has only DM0 open (between the two)
dmall, dm1 = dict(FVA_WARM_TEST_DEMANDS="3"), dict(FVA_WARM_TEST_DEMANDS="3", FVA_WARM_TEST_DEMANDS_OPEN="0")
assert fva_env(dmall, "--run", "dm_all", "--workers", "2").returncode == 0
assert fva_env(dm1, "--run", "dm1_fresh", "--workers", "2").returncode == 0
assert fva_env(dm1, "--run", "dm1_both", "--workers", "2", "--reuse", "dm_all", "--reuse-below", "ref").returncode == 0
cd1 = cold_fva(dm1); P1 = np.load(f"{OUT}/dm1_fresh/fva_ranges.npz"); P2 = np.load(f"{OUT}/dm1_both/fva_ranges.npz")
for P in (P1, P2):
    assert np.allclose(P["fmax"], cd1[0], atol=1e-6) and np.allclose(P["fmin"], cd1[1], atol=1e-6), "one-demand ranges differ from cold FVA"
R0 = np.load(f"{OUT}/ref/fva_ranges.npz"); n0 = len(R0["fmin"])
moved = int(((np.abs(P1["fmin"][:n0] - R0["fmin"]) > 1e-6) | (np.abs(P1["fmax"][:n0] - R0["fmax"]) > 1e-6)).sum())
assert moved > 0, "the open demand must change some range, or the test proves nothing"
bi = json.loads(open(f"{OUT}/dm1_both/timing.jsonl").readline())["reuse"]["below"]
assert bi["appended"] == 3 and bi["feasible"] > 0 and bi["inner_beyond_outer"] == 0 and bi["ends_equal_max"] + bi["ends_equal_min"] > 0, bi
print(f"reuse below + above (one of 3 demands open, {moved} ranges differ from no demand): matches fresh run and cold FVA; LPs {lp_count('dm1_both')} vs "
      f"{lp_count('dm1_fresh')} fresh; ends equal from both sides {bi['ends_equal_max']} max / {bi['ends_equal_min']} min; "
      f"{bi['feasible']} of {bi['vectors']} vectors from below")
r = fva_env(dict(dm1, FVA_WARM_TEST_ZERO="r20"), "--run", "dm1_tight", "--reuse-below", "ref")
assert r.returncode != 0 and "tighter" in (r.stdout + r.stderr), "a tighter bound must refuse --reuse-below"
print("reuse below, tighter bound: refused")

lines = [json.loads(l) for l in open(ip)]
print(f"OK: {len(lb)} reactions; resumed run matches reference and cold FVA; map run matches no-map run; "
      f"{os.path.basename(ip)} has {len(lines)} complete lines after resume")
