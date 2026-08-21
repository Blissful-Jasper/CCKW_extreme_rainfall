#!/usr/bin/env bash
#SBATCH -A mh1498
#SBATCH -J MOAAP20M_MCS
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --mail-user=xianpu.ji@mpimet.mpg.de
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/slurm/log_moaap20m_mcs_%x_%A_%a.log

# Usage examples:
#
# Inspect task counts:
#   bash submit_moaap20m_mcs_streaming.sh
#
# CNTL chunk stage, 1980-1993, 5-day chunks.  The plan command reports
# chunk_array=0-1022 for the default 14-year period.
#   sbatch --array=0-1022%8 --export=STAGE=chunk,EXPERIMENT=cntl submit_moaap20m_mcs_streaming.sh
# The chunk stage is restart-safe.  If a job is interrupted, submit the same
# command again; completed compatible chunks are reused.  You may also extend
# END later without invalidating earlier full chunks.  Only the old shortened
# end chunk from a pilot window is rerun because its date range changes.
#
# P4K chunk stage in parallel:
#   sbatch --array=0-1022%8 --export=STAGE=chunk,EXPERIMENT=p4k submit_moaap20m_mcs_streaming.sh
# CNTL and P4K together.  Levante counts every array element against
# AssocMaxSubmitJobLimit, so use TASK_STRIDE=1000 to cover the default 2046
# chunk tasks with a 1000-element array.  For monthly finalization there are
# 168 months per experiment, so the combined month array is 0-335.
#   sbatch --array=0-999%16 --export=STAGE=chunk,EXPERIMENTS="cntl p4k",TASK_STRIDE=1000 submit_moaap20m_mcs_streaming.sh
#   sbatch --export=STAGE=build-maps,EXPERIMENTS="cntl p4k" submit_moaap20m_mcs_streaming.sh
#   sbatch --array=0-335%8 --export=STAGE=finalize-month,EXPERIMENTS="cntl p4k" submit_moaap20m_mcs_streaming.sh
#
# Build all stitching maps after chunk jobs finish:
#   sbatch --export=STAGE=build-maps,EXPERIMENT=cntl submit_moaap20m_mcs_streaming.sh
#
# Publish monthly masks/summaries.  Defaults have month_array=0-167.
#   sbatch --array=0-167%4 --export=STAGE=finalize-month,EXPERIMENT=cntl submit_moaap20m_mcs_streaming.sh
#
# January-1980 pilot:
#   sbatch --array=0-6%4 --export=STAGE=chunk,EXPERIMENT=cntl,START=1980-01-01,END=1980-01-31 submit_moaap20m_mcs_streaming.sh
#   sbatch --array=0 --export=STAGE=finalize-month,EXPERIMENT=cntl,START=1980-01-01,END=1980-01-31 submit_moaap20m_mcs_streaming.sh
# Resume/extend after the pilot to the full period:
#   sbatch --array=0-1022%8 --export=STAGE=chunk,EXPERIMENT=cntl,START=1980-01-01,END=1993-12-31 submit_moaap20m_mcs_streaming.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/work/mh1498/m301257/code_extreme_event}"
PYTHON_BIN="${PYTHON_BIN:-/home/m/m301257/.conda/envs/xianpu/bin/python}"
RUNNER="${RUNNER:-${PROJECT_DIR}/scripts/run_moaap20m_mcs_streaming.py}"
EXPERIMENT="${EXPERIMENT:-cntl}"
EXPERIMENTS="${EXPERIMENTS:-${EXPERIMENT}}"
START="${START:-1980-01-01}"
END="${END:-1993-12-31}"
CHUNK_DAYS="${CHUNK_DAYS:-5}"
MONTH_HALO_DAYS="${MONTH_HALO_DAYS:-2}"
STAGE="${STAGE:-plan}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
TASK_STRIDE="${TASK_STRIDE:-0}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_moaap20m_mcs_${SLURM_JOB_ID:-manual}}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/cache_moaap20m_mcs_${SLURM_JOB_ID:-manual}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

if [[ "$EXPERIMENTS" == "all" || "$EXPERIMENTS" == "both" ]]; then
  EXPERIMENTS="cntl p4k"
fi
read -r -a EXPERIMENT_LIST <<< "$EXPERIMENTS"

chunk_count() {
  local start_seconds end_seconds days
  start_seconds="$(date -u -d "$START" +%s)"
  end_seconds="$(date -u -d "$END" +%s)"
  days=$(( (end_seconds - start_seconds) / 86400 + 1 ))
  echo $(( (days + CHUNK_DAYS - 1) / CHUNK_DAYS ))
}

month_count() {
  local current end_month count
  current="${START:0:7}-01"
  end_month="${END:0:7}-01"
  count=0
  while [[ "$current" < "$end_month" || "$current" == "$end_month" ]]; do
    count=$((count + 1))
    current="$(date -u -d "$current + 1 month" +%F)"
  done
  echo "$count"
}

select_experiment_task() {
  local tasks_per_experiment="$1"
  local global_task_id="${2:-$TASK_ID}"
  local experiment_index=$((global_task_id / tasks_per_experiment))
  LOCAL_TASK_ID=$((global_task_id % tasks_per_experiment))
  if (( experiment_index >= ${#EXPERIMENT_LIST[@]} )); then
    return 1
  fi
  SELECTED_EXPERIMENT="${EXPERIMENT_LIST[experiment_index]}"
  return 0
}

run_runner() {
  local experiment="$1"
  shift
  local source_root="${SOURCE_ROOT:-${PROJECT_DIR}/data/mcs_tracking_inputs_0p1deg_tropics_cdo_daily/${experiment}}"
  local output_root="${OUTPUT_ROOT:-${PROJECT_DIR}/data/mcs_tracking/moaap20m/${experiment}}"
  "$PYTHON_BIN" "$RUNNER" \
    --experiment "$experiment" \
    --source-root "$source_root" \
    --output-root "$output_root" \
    --start "$START" \
    --end "$END" \
    --chunk-days "$CHUNK_DAYS" \
    --month-halo-days "$MONTH_HALO_DAYS" \
    "$@"
}

case "$STAGE" in
  plan)
    for experiment in "${EXPERIMENT_LIST[@]}"; do
      run_runner "$experiment" plan
    done
    ;;
  chunk)
    tasks_per_experiment="$(chunk_count)"
    total_tasks=$((tasks_per_experiment * ${#EXPERIMENT_LIST[@]}))
    step="${TASK_STRIDE:-0}"
    if (( step <= 0 )); then
      step="$total_tasks"
    fi
    global_task_id="$TASK_ID"
    while (( global_task_id < total_tasks )); do
      if select_experiment_task "$tasks_per_experiment" "$global_task_id"; then
        run_runner "$SELECTED_EXPERIMENT" run-chunk --chunk-index "$LOCAL_TASK_ID"
      fi
      global_task_id=$((global_task_id + step))
    done
    ;;
  build-maps)
    for experiment in "${EXPERIMENT_LIST[@]}"; do
      run_runner "$experiment" build-maps
    done
    ;;
  finalize-month)
    tasks_per_experiment="$(month_count)"
    total_tasks=$((tasks_per_experiment * ${#EXPERIMENT_LIST[@]}))
    step="${TASK_STRIDE:-0}"
    if (( step <= 0 )); then
      step="$total_tasks"
    fi
    global_task_id="$TASK_ID"
    while (( global_task_id < total_tasks )); do
      if select_experiment_task "$tasks_per_experiment" "$global_task_id"; then
        run_runner "$SELECTED_EXPERIMENT" finalize-month --month-index "$LOCAL_TASK_ID"
      fi
      global_task_id=$((global_task_id + step))
    done
    ;;
  *)
    echo "Unknown STAGE=$STAGE; use plan, chunk, build-maps, or finalize-month" >&2
    exit 2
    ;;
esac
