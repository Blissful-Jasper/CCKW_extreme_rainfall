#!/usr/bin/env bash
#SBATCH -A mh1498
#SBATCH -J PR_MCS_MAPS
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --mail-user=xianpu.ji@mpimet.mpg.de
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/slurm/log_pr_mcs_maps_%j.log

set -euo pipefail

project_dir="${PROJECT_DIR:-/work/mh1498/m301257/code_extreme_event}"
python_bin="${PYTHON_BIN:-/home/m/m301257/.conda/envs/xianpu/bin/python}"
runner="${RUNNER:-${project_dir}/scripts/analyze_precip_extreme_mcs_spatial.py}"
stage="${STAGE:-all}"
year="${YEAR:-1980}"
workers="${WORKERS:-12}"
time_chunk="${TIME_CHUNK:-6}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_pr_mcs_${SLURM_JOB_ID:-manual}}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/cache_pr_mcs_${SLURM_JOB_ID:-manual}}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

"$python_bin" "$runner" "$stage" \
    --year "$year" \
    --workers "$workers" \
    --time-chunk "$time_chunk" \
    "$@"

# Default full workflow:
#   sbatch slurm/submit_precip_extreme_mcs_spatial.sh
# Resume after interruption by submitting the same command again.
# Plot an existing annual cache only:
#   sbatch --export=ALL,STAGE=plot slurm/submit_precip_extreme_mcs_spatial.sh
