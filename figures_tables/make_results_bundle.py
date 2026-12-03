"""Collect the run records behind the figures and tables of the ultraFastFVA paper into one results folder.

1. What is this for? The figure and table scripts in this folder read only this results folder (and the nine models),
   so anyone who downloads it (Zenodo) can regenerate every number of the paper without solving an LP.
2. Why this way? The runs were made in several output folders over two weeks. Copying the few small files each
   script needs (timing.jsonl, run.json, fva_ranges.npz, counts logs, the time samples and the fastFVA sample log)
   gives one stable layout. Flux vectors and duals are not copied, as no figure or table reads them, and they are
   about 1 TB.
3. What does it depend on? The Python standard library only.
4. What are we assuming, and what could go wrong? The source paths below are those of the original runs on the
   authors' computer, so this script is run once, by the authors. A missing source file stops it, so the folder is
   never written incomplete. The models are not copied (they are Supplementary Data S4, deposited separately).
5. How would we know it's working? It lists every file it copied, and check_results_bundle() asserts that every file
   the other scripts read is present.

Usage: python make_results_bundle.py <source output folder> <results folder>
"""
import os, shutil, sys

# Table 1, Figure S2 and Supplementary Data S3: complete FVA on 28 workers
TABLE1_RUNS = {
    "Harvey": "repeat_28workers_2026-11-07/Harvey/full",
    "PKU-Harvey": "repeat_28workers_2026-11-07/PKU-Harvey/full",
    "FBIP_D0026": "microbiome_FBIP_v2_2026-11-16/D0026_biomass1/full",
    "FBIP_D0061": "microbiome_FBIP_v2_2026-11-16/D0061_biomass1/full",
    "FBIP_D0420": "microbiome_FBIP_v2_2026-11-16/D0420_biomass1/full",
    "ERR525696": "repeat_28workers_2026-11-07/ERR525696/full",
    "ERR525947": "repeat_28workers_2026-11-07/ERR525947/full",
    "ERR525858": "repeat_28workers_2026-11-07/ERR525858/full",
    "mWBM_S5": "mWBM_S5_fva_2026-11-05/S5/full",
}
# Table 1: estimated solving time (map counts and a sample of LPs solved on one worker)
TABLE1_ESTIMATES = {
    "Harvey": ("harvey_estimate_2026-11-18/Harvey", "sample20b"),
    "PKU-Harvey": ("harvey_estimate_2026-11-18/PKU-Harvey", "sample20b"),
    "FBIP_D0026": ("microbiome_FBIP_v2_2026-11-16/D0026_biomass1", "sample20b"),
    "FBIP_D0061": ("microbiome_FBIP_v2_2026-11-16/D0061_biomass1", "sample20b"),
    "FBIP_D0420": ("microbiome_FBIP_v2_2026-11-16/D0420_biomass1", "sample20b"),
    "ERR525696": ("host_microbiome_fva_2026-11-05/ERR525696", "sample20b"),
    "ERR525947": ("host_microbiome_fva_2026-11-05/ERR525947", "sample20b"),
    "ERR525858": ("host_microbiome_fva_2026-11-05/ERR525858", "sample20b"),
    "mWBM_S5": ("mWBM_S5_fva_2026-11-05/real", "sample100"),
}
# Figure S1, Supplementary Tables S1 to S4 and Supplementary Data S2: Harvey and PKU-Harvey with and without reductions
COMPARISON_RUNS = {
    "harvey_reference_1": "gurobi_presolve_once_2026-11-03/fva_warm/harvey1",
    "harvey_reference_2": "gurobi_presolve_once_2026-11-03/fva_warm/harvey_nomaps_w8",
    "harvey_reductions": "gurobi_presolve_once_2026-11-03/fva_warm/harvey_maps",
    "pku_reference": "pku_harvey_2026-11-04/fva/pku_noshortcuts",
    "pku_reductions": "pku_harvey_2026-11-04/fva/pku_maps_noreuse",
    "pku_reductions_reuse": "pku_harvey_2026-11-04/fva/pku1",
}
FASTFVA = "gurobi_presolve_once_2026-11-03/fastfva_sample"
# check of the presolved model: LPs solved on the full model with Gurobi's default settings (settings benchmark)
PRESOLVE_CHECK = {"Harvey": "Harvey", "PKU-Harvey": "PKU_Harvey", "FBIP_D0026": "D0026v2", "FBIP_D0061": "D0061v2",
                  "FBIP_D0420": "D0420v2", "ERR525696": "ERR525696", "ERR525947": "ERR525947", "ERR525858": "ERR525858",
                  "mWBM_S5": "mWBM_S5"}
PRESOLVE_CHECK_DIR = "settings_bench_2026-11-13/method/default"
RUN_FILES = ("timing.jsonl", "run.json", "fva_ranges.npz")
S5_EXTRA = ("fva.log", "watch.log", "fva_ranges_firstpass_2026-11-07.npz", "timing_firstpass_2026-11-07.jsonl")


def copy(src, dst):
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    print("copied", os.path.relpath(dst, OUT))


def check_results_bundle(root):
    """Every file the figure and table scripts read must be in the results folder."""
    need = []
    for k in TABLE1_RUNS:
        need += [f"table1/{k}/{f}" for f in RUN_FILES]
    need += [f"table1/mWBM_S5/{f}" for f in S5_EXTRA]
    for k, (_, s) in TABLE1_ESTIMATES.items():
        need += [f"estimates/{k}/{s}/timing.jsonl"]
    for k in COMPARISON_RUNS:
        need += [f"comparison/{k}/{f}" for f in RUN_FILES]
    need += ["fastfva_sample/run.log", "fastfva_sample/run_cplex_primal.log", "fastfva_sample/README.md"]
    need += [f"presolve_check/{k}" for k in PRESOLVE_CHECK]
    missing = [p for p in need if not os.path.exists(os.path.join(root, p))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing from {root}: {missing[:5]}")
    return len(need)


if __name__ == "__main__":
    SRC, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    for k, d in TABLE1_RUNS.items():
        for f in RUN_FILES + (S5_EXTRA if k == "mWBM_S5" else ()):
            copy(f"{SRC}/{d}/{f}", f"{OUT}/table1/{k}/{f}")
    for k, (d, s) in TABLE1_ESTIMATES.items():
        counts = "counts_rel.log" if os.path.exists(f"{SRC}/{d}/counts_rel.log") else "counts.log"
        copy(f"{SRC}/{d}/{counts}", f"{OUT}/estimates/{k}/{counts}")
        copy(f"{SRC}/{d}/{s}/timing.jsonl", f"{OUT}/estimates/{k}/{s}/timing.jsonl")
    for k, d in COMPARISON_RUNS.items():
        for f in RUN_FILES:
            copy(f"{SRC}/{d}/{f}", f"{OUT}/comparison/{k}/{f}")
    for f in ("README.md", "run.log", "run_cplex_primal.log", "ranges.tsv", "ranges_cplex_primal.tsv"):
        copy(f"{SRC}/{FASTFVA}/{f}", f"{OUT}/fastfva_sample/{f}")
    import glob
    for k, b in PRESOLVE_CHECK.items():
        fs = sorted(glob.glob(f"{SRC}/{PRESOLVE_CHECK_DIR}/{b}/lp_w*.jsonl"))
        if not fs: raise FileNotFoundError(f"{SRC}/{PRESOLVE_CHECK_DIR}/{b}")
        for f in fs: copy(f, f"{OUT}/presolve_check/{k}/{os.path.basename(f)}")
    print(f"results folder complete: {check_results_bundle(OUT)} files checked")
