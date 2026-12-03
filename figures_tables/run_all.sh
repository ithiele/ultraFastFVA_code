#!/bin/sh
# Regenerate every figure, table and supplementary data file of the ultraFastFVA paper. No LP is solved, except one
# presolve of Harvey (about 1 s) for Supplementary Data S1.
# Usage: sh run_all.sh <results folder> <models folder> <output folder>
# The results folder and the models folder are Supplementary Data S5 and S4 of the paper (Zenodo).
set -e
R=$1; M=$2; O=$3; H=$(dirname "$0"); mkdir -p "$O"
python "$H/make_table1.py" "$R" "$O"
python "$H/make_supplementary.py" "$R" "$M/Harvey-1.04o_2_wbmv1.0-original_physiol-EUAverageDiet1.0_db2026-10-21_classic.mat" "$O"
python "$H/fastfva_estimate.py" "$R" | tee "$O/fastfva_estimate.txt"
python "$H/presolve_check.py" "$R" | tee "$O/presolve_check.txt"
python "$H/figure1_overview.py" "$O"
python "$H/figure_S2_size_vs_solving_time.py" "$O"
python "$H/figure_S1_reductions_same_ranges.py" "$R" "$O"
echo "all figures and tables written to $O"
