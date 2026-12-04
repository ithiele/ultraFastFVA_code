# ultraFastFVA

Flux variability analysis (FVA) for large- and huge-scale metabolic models, such as the whole-body models of human
metabolism (WBMs) and host-microbiome models with up to about 1.2 million reactions.

ultraFastFVA gives the same minimum and maximum flux values as a standard FVA. It is faster because it

- presolves the model once (Gurobi, zero objective, `DualReductions=0`) and solves the LPs on the smaller presolved model;
- determines the flux ranges of many reactions without an LP (three reductions):
  - **bounds reduction**: reactions with equal bounds, or forced to zero by the bounds;
  - **structural reduction**: reactions tied to another reaction by a fixed ratio in S, or forced to zero by S;
  - **substitution**: reactions removed by the presolve are optimised on the presolved model as a linear expression
    of the kept reactions;
- skips an LP when a flux vector found earlier already places the reaction at its bound;
- solves the remaining LPs in parallel with a warm-started primal simplex algorithm;
- optionally reuses the stored flux vectors of a previous FVA of the same model (for example before a knockout).

The method and its validation are described in the paper (Thiele and Fleming, *ultraFastFVA: Flux variability
analysis for large- and huge-scale metabolic models*, submitted).

## Repository

| Folder | Content |
|---|---|
| `src/` | ultraFastFVA: the Python module `ultrafastfva.py` (functions and command line), the solver `fva_warm.py` and its modules, the MATLAB function `ultraFastFVA.m`, and the tests in `src/tests/` |
| `figures_tables/` | the scripts that regenerate every figure, table and supplementary data file of the paper from the stored run records |

No model, run output or data file is kept in this repository. The models and run records of the paper are on Zenodo
(see *Reproducing the paper*).

## Requirements

- Python 3.11 or later with numpy, scipy and gurobipy (tested with Python 3.13, numpy 2.5.1, scipy 1.18.0, gurobipy
  13.0.2). See `requirements.txt`.
- A Gurobi licence. Free academic licences are available from Gurobi.
- Optional: COBRApy (tested with 0.32.1) to pass a `cobra.Model`. MATLAB (any recent release) to call
  `ultraFastFVA.m`.

```bash
pip install -r requirements.txt
```

## Use

### Python

```python
import sys; sys.path.insert(0, "path/to/ultraFastFVA_code/src")
import ultrafastfva as uf

res = uf.fva("model.mat", "fva_out", workers=8)      # COBRA Toolbox .mat file, cobra.Model or dict
res["fmin"], res["fmax"], res["rxns"]                 # NaN where a value could not be determined
```

For many small models, such as microbe reconstructions, use the batch mode:

```python
r = uf.fva_batch("models_folder", "batch_out", jobs=24)       # a folder of .mat files, a list of paths, or a list file
r["counts"]                                                    # e.g. {'ok': 95, 'infeasible': 1}
res = uf.load_result("batch_out/<model file name>/fva")        # the same run folder as uf.fva writes
```

`uf.fva` starts new Python processes for every model, which takes about 1.6 s and is negligible for a large model. For
a reconstruction of about 1,000 reactions, the LPs take about 0.1 s, so the start-up dominates. `uf.fva_batch` starts
`jobs` processes once, and each solves one model after the other. Every record is appended to `batch_out/batch.jsonl`.
A batch that is started again solves only the models that are not finished. Vectors and duals are stored by default
(about 1.2 MB per model of 1,000 reactions, about 0.4 MB with `store_vectors=False`).

`uf.estimate("model.mat", "fva_out")` estimates the solving time of a complete FVA from a sample of 20 reactions,
before a run is started. `uf.feasibility("model.mat")` checks whether the model is feasible with several solver
settings. `uf.load_cobra("model.mat")` loads a COBRA Toolbox model into COBRApy **with** its coupling constraints.

### Command line

```bash
python src/ultrafastfva.py fva model.mat fva_out --workers 8
python src/ultrafastfva.py estimate model.mat fva_out --workers 8
python src/ultrafastfva.py check model.mat
python src/ultrafastfva.py fva model.mat fva_out --run ko --reuse fva_out/fva     # reuse a previous FVA
python src/ultrafastfva.py batch models_folder batch_out --jobs 24               # many small models
```

### MATLAB

```matlab
addpath('path/to/ultraFastFVA_code/src')
[minFlux, maxFlux, info] = ultraFastFVA(model, 'workers', 8);
[minFlux, maxFlux] = ultraFastFVA(model, 'rxnNameList', {'EX_glc_D[e]'});
```

`ultraFastFVA.m` saves the model, calls the Python command line and returns the minimum and maximum flux values. The
Python with gurobipy is taken from the environment variable `ULTRAFASTFVA_PYTHON`, else `python3`.

## What ultraFastFVA assumes

- The FVA is over the whole feasible set {S v = 0, C v ≤ 0 or ≥ 0, lb ≤ v ≤ ub}. There is no "fraction of the
  optimum" option. To fix growth, set the bounds of the biomass reaction(s), for example to [1, 1]. A model with a
  non-zero right-hand side `b` or `d`, or an inequality `csense`, is refused.
- COBRApy's `load_matlab_model` does not load the coupling constraints of a COBRA Toolbox model file and gives no
  warning (COBRApy 0.32.1). Pass the `.mat` file itself, or load it with `uf.load_cobra`. ultraFastFVA warns when it
  receives a `cobra.Model` without coupling constraints.
- Each LP has a time limit of 120 s in a first pass. LPs that reach it are solved again in one retry pass with 300 s.
  An LP reported as infeasible by the simplex algorithm is solved again with stricter numerics, from the starting
  basis, with the unscaled dual simplex algorithm, and finally with the barrier algorithm. An LP that is not solved
  then is reported as unsolved (NaN), never as a bound or 0.
- Flux vectors (and duals) of every LP are stored by default, about 4 bytes × reactions per LP. Use
  `store_vectors=False` (`--no-vectors`) for very large models. Without vectors, a later FVA cannot reuse this one.
- With several workers, `uf.fva` starts them 3 s apart (`stagger_s`), because building a huge model needs far more
  memory than solving it. For a small model this delay is longer than the FVA: use one worker, or the batch mode.
- Every run writes its Gurobi log (one file per worker, with a marker line before each LP) into the run folder.

## Tests

```bash
cd src
python tests/test_resume.py                 # bookkeeping, resume after a crash, reductions, reuse (generated network)
python tests/test_ultrafastfva.py           # wrapper against a plain FVA (generated model of 406 reactions)
python tests/test_batch.py                  # batch mode against fva() and a plain FVA (generated models)
python tests/test_ultrafastfva_cobrapy.py   # cobra.Model input (needs COBRApy); set UFVA_TEST_COBRA_MAT for part 2
```

The tests generate their models in code and need no data file.

## Reproducing the paper

1. Download the models (Supplementary Data S4) and the run records (Supplementary Data S5) from Zenodo
   (DOI to be added on release).
2. Run

   ```bash
   sh figures_tables/run_all.sh <run records folder> <models folder> <output folder>
   ```

   This writes Table 1, Figure 1, Supplementary Figures S1 and S2, Supplementary Tables S1 to S4 and Supplementary
   Data S1 to S3, and recomputes the fastFVA comparison. Each script asserts the values printed in the paper. No LP
   is solved, except one presolve of Harvey for Supplementary Data S1.

`figures_tables/make_results_bundle.py` documents how the run records were collected from the original runs.

## Licence

MIT, see `LICENSE`. Gurobi is commercial software with free academic licences.
