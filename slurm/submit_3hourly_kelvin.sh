#!/usr/bin/env bash
#SBATCH -A mh1498
#SBATCH -J KELVIN3H
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --mail-user=xianpu.ji@mpimet.mpg.de
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/slurm/log_kelvin3h_%x_%A_%a.log

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/work/mh1498/m301257/code_extreme_event}"
PYTHON_BIN="${PYTHON_BIN:-/home/m/m301257/.conda/envs/xianpu/bin/python}"
RUNNER="${RUNNER:-${PROJECT_DIR}/scripts/run_3hourly_kelvin_slurm.py}"
STAGE="${STAGE:-plan}"
EXPERIMENT="${EXPERIMENT:-cntl}"
CHUNK_DAYS="${CHUNK_DAYS:-5}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

export OMP_NUM_THREADS="$WORKERS"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_kelvin3h_${SLURM_JOB_ID:-manual}}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/cache_kelvin3h_${SLURM_JOB_ID:-manual}}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

common=(--experiment "$EXPERIMENT" --chunk-days "$CHUNK_DAYS")
case "$STAGE" in
  plan) "$PYTHON_BIN" "$RUNNER" plan "${common[@]}" ;;
  weights) "$PYTHON_BIN" "$RUNNER" weights "${common[@]}" ;;
  chunk) "$PYTHON_BIN" "$RUNNER" chunk "${common[@]}" --chunk-index "$TASK_ID" ;;
  chunks-all) "$PYTHON_BIN" "$RUNNER" chunks-all "${common[@]}" ;;
  finalize) "$PYTHON_BIN" "$RUNNER" finalize "${common[@]}" ;;
  filter) "$PYTHON_BIN" "$RUNNER" filter "${common[@]}" --workers "$WORKERS" ;;
  all) "$PYTHON_BIN" "$RUNNER" all "${common[@]}" --workers "$WORKERS" ;;
  *) echo "Unknown STAGE=$STAGE" >&2; exit 2 ;;
esac

# Single-node submission (no job array, only one compute node at a time):
#   sbatch --export=ALL,STAGE=chunks-all,EXPERIMENT=cntl submit_3hourly_kelvin.sh
# Re-submit the same command after walltime; valid chunks are skipped.
# After all chunks finish:
#   jid_f=$(sbatch --parsable --export=ALL,STAGE=finalize,EXPERIMENT=cntl submit_3hourly_kelvin.sh)
#   sbatch --dependency=afterok:$jid_f --mem=128G --export=ALL,STAGE=filter,EXPERIMENT=cntl submit_3hourly_kelvin.sh
#
# If the full workflow fits within one allocation, use:
#   sbatch --time=08:00:00 --mem=128G --export=ALL,STAGE=all,EXPERIMENT=cntl submit_3hourly_kelvin.sh
