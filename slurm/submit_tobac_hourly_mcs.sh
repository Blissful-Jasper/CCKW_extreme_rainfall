#!/usr/bin/env bash
#SBATCH -A mh1498
#SBATCH -J TOBAC_MCS
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=5
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --mail-user=xianpu.ji@mpimet.mpg.de
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/slurm/log_tobac_mcs_%A_%a.log

# Submit examples (full interval).  Use detect-month rather than a 5,114-task
# daily array: Levante counts every array element against AssocMaxSubmitJobLimit.
# Each detect-month task still opens/detects one day at a time and resumes from
# the individual daily checkpoints.
#   sbatch --array=0-167%12 --export=STAGE=detect-month ./submit_tobac_hourly_mcs.sh
#   sbatch --array=0-167%8 --export=STAGE=month ./submit_tobac_hourly_mcs.sh
#   sbatch --export=STAGE=stitch ./submit_tobac_hourly_mcs.sh
# January-1980 pilot:
#   sbatch --array=0 --export=STAGE=detect-month,START=1980-01-01,END=1980-01-31 ./submit_tobac_hourly_mcs.sh
#   sbatch --array=0 --export=STAGE=month,START=1980-01-01,END=1980-01-31 ./submit_tobac_hourly_mcs.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/work/mh1498/m301257/code_extreme_event}"
PYTHON_BIN="${PYTHON_BIN:-/home/m/m301257/.conda/envs/xianpu/bin/python}"
RUNNER="${RUNNER:-${PROJECT_DIR}/scripts/run_tobac_hourly_mcs.py}"
SOURCE_ROOT="${SOURCE_ROOT:-${PROJECT_DIR}/data/mcs_tracking_inputs_0p1deg_tropics_cdo_daily/cntl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/data/mcs_tracking/tobac_hourly_cntl}"
START="${START:-1980-01-01}"
END="${END:-1993-12-31}"
STAGE="${STAGE:-detect}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_tobac_${SLURM_JOB_ID:-manual}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "$MPLCONFIGDIR"

common=(--source-root "$SOURCE_ROOT" --output-root "$OUTPUT_ROOT" --start "$START" --end "$END")
case "$STAGE" in
  detect)
    day="$(date -u -d "$START + ${TASK_ID} days" +%F)"
    if [[ "$day" > "$END" ]]; then
      echo "Array index ${TASK_ID} is outside ${START}..${END}; nothing to do."
      exit 0
    fi
    "$PYTHON_BIN" "$RUNNER" detect-day "${common[@]}" --date "$day"
    ;;
  detect-month|month)
    month="$(date -u -d "${START:0:7}-01 + ${TASK_ID} months" +%Y%m)"
    end_month="${END:0:4}${END:5:2}"
    if [[ "$month" > "$end_month" ]]; then
      echo "Array index ${TASK_ID} is outside ${START}..${END}; nothing to do."
      exit 0
    fi
    if [[ "$STAGE" == "detect-month" ]]; then
      day="$(date -u -d "${month:0:4}-${month:4:2}-01" +%F)"
      next_month="$(date -u -d "${month:0:4}-${month:4:2}-01 + 1 month" +%F)"
      while [[ "$day" < "$next_month" ]] && [[ ! "$day" > "$END" ]]; do
        if [[ ! "$day" < "$START" ]]; then
          "$PYTHON_BIN" "$RUNNER" detect-day "${common[@]}" --date "$day"
        fi
        day="$(date -u -d "$day + 1 day" +%F)"
      done
    else
      "$PYTHON_BIN" "$RUNNER" run-month "${common[@]}" --month "$month"
    fi
    ;;
  stitch)
    "$PYTHON_BIN" "$RUNNER" stitch "${common[@]}"
    ;;
  *)
    echo "Unknown STAGE=$STAGE; use detect, detect-month, month, or stitch" >&2
    exit 2
    ;;
esac
