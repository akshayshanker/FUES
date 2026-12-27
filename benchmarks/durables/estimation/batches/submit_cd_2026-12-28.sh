#!/bin/bash
# submit_cd_2026-12-28.sh — first Cobb-Douglas estimations on observed data (28 Dec 2026): twelve jobs,
# about 225k SU expected if they converge as fast as the separable runs, 599k SU at the walltime limits.
#
# Same xxl layout as the separable a_max = 20 runs of 29 Sep 2026 and their repeats of 22, 23 and
# 26 Dec 2026 (93-97.5% CPU usage per job): 4,160 ranks on 40 normalsr nodes, 104 ranks per node,
# 3-iteration segments, Python environment staged on jobfs. The Cobb-Douglas job scripts differ
# from the separable ones in three lines (job name, title comment, MOD).
#
# Grid limits of the separable runs at a_max = 20: a_max = 20, h_max = 10, w_max = 25. The
# Cobb-Douglas settings file has a_max = 7.5, h_max = 7.5 and w_max = 12.
#
#   bash benchmarks/durables/estimation/batches/submit_cd_2026-12-28.sh seed42     # women and men, EGM and NEGM, CE seed 42
#   bash benchmarks/durables/estimation/batches/submit_cd_2026-12-28.sh seed7      # the same four at CE seed 7
#   bash benchmarks/durables/estimation/batches/submit_cd_2026-12-28.sh seed2026   # the same four at CE seed 2026
#
# Run from the repository root, one group at a time about ten minutes apart, so that at most four
# jobs copy the environment from /home at once. No delayed start times (qsub -a). Walltimes are
# the script defaults (5, 6, 6 and 7 hours); a run that reaches its limit stops on its checkpoint
# and is resumed with RUN_ID=<run id>,RESUME=1. Results are filed under
# /g/data/tp66/results/durables/estimation/cobb_douglas/<spec>/est_<run id>/; every job writes a manifest.
set -euo pipefail
D=benchmarks/durables/estimation/data-estimation/cobb_douglas
P=PURPOSE=cd-amax20-hmax10-2026-12-28
LIMITS='EXTRA_SETTINGS=a_max=20;h_max=10;w_max=25'

sub() {   # sub <job name> <script> <specification>
    [ -f "examples/durables/syntax/cobb_douglas/estimation/$3" ] || { echo "ERROR: no specification $3" >&2; exit 1; }
    local id; id=$(qsub -N "$1" -v "SPEC=$3,$LIMITS,$P" "$2")
    printf '  %-15s %-58s %s\n' "$1" "$3" "$id"
}
four() {  # four <seed>: the four jobs of one CE seed
    local s=""; [ "$1" = 42 ] || s="_seed$1"
    sub "cdEGM_s$1"   "$D/females/run_xxl_egm.pbs"      "baseline_xlarge_egm_amax20_hmax10$s.yaml"
    sub "cdNEGM_s$1"  "$D/females/run_xxl_negm.pbs"     "baseline_xlarge_negm_amax20_hmax10$s.yaml"
    sub "cdEGMm_s$1"  "$D/males/run_xxl_egm_males.pbs"  "baseline_xlarge_egm_males_amax20_hmax10$s.yaml"
    sub "cdNEGMm_s$1" "$D/males/run_xxl_negm_males.pbs" "baseline_xlarge_negm_males_amax20_hmax10$s.yaml"
}

[ -f pyproject.toml ] || { echo "ERROR: run from the repository root" >&2; exit 1; }
case "${1:-}" in
seed42)   four 42 ;;
seed7)    four 7 ;;
seed2026) four 2026 ;;
*) echo "usage: $0 seed42|seed7|seed2026" >&2; exit 1 ;;
esac
