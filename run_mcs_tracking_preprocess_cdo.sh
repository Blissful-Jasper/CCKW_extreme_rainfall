#!/usr/bin/env bash
#SBATCH -A mh1498
#SBATCH -J MCS_CDO_PREP
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=5
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --array=0-29
#SBATCH --mail-user=xianpu.ji@mpimet.mpg.de
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/slurm/log_mcs_cdo_preprocess_%A_%a.log

set -euo pipefail

# Fast CDO preprocessing for ICON C5 MCS tracking inputs.
#
# This script writes one output file per experiment and day.  It extracts only
# pr and rlut by default, remaps the R02B08 hpz8 HEALPix PT20M data directly to
# a tropical 0.1 degree lon-lat grid, and skips existing daily outputs.
#
# Examples:
#   sbatch ./run_mcs_tracking_preprocess_cdo.sh
#   YEARS=1979-1981 sbatch --array=0-5 ./run_mcs_tracking_preprocess_cdo.sh
#   EXPERIMENTS="cntl p4k 4co2" sbatch --array=0-44 ./run_mcs_tracking_preprocess_cdo.sh
#   DRY_RUN=1 ./run_mcs_tracking_preprocess_cdo.sh
#   ./run_mcs_tracking_preprocess_cdo.sh
#   YEARS=1979-1981 EXPERIMENTS="cntl p4k" ./run_mcs_tracking_preprocess_cdo.sh
#   VARIABLES="pr rlut tas" ./run_mcs_tracking_preprocess_cdo.sh

PROJECT_DIR="${PROJECT_DIR:-/work/mh1498/m301257/code_extreme_event}"
SOURCE_ROOT="${SOURCE_ROOT:-/work/mh1570/C5/experiments}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/data/mcs_tracking_inputs_0p1deg_tropics_cdo_daily}"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs/mcs_tracking_preprocess_cdo}"
GRID_FILE="${GRID_FILE:-${PROJECT_DIR}/scripts/grid_tropics_0p1.txt}"
WEIGHT_DIR="${WEIGHT_DIR:-${PROJECT_DIR}/data/remap_weights}"
WEIGHT_FILE="${WEIGHT_FILE:-${WEIGHT_DIR}/weights_R02B08_hpz8_to_tropics_0p1_bil.nc}"

CDO="${CDO:-/sw/spack-levante/cdo-2.5.0-2y3oih/bin/cdo}"
CDO_THREADS="${CDO_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
COMPRESSION_LEVEL="${COMPRESSION_LEVEL:-4}"
STEPS_PER_DAY="${STEPS_PER_DAY:-72}"
USE_WEIGHTS="${USE_WEIGHTS:-1}"
WEIGHT_LOCK_DIR="${WEIGHT_LOCK_DIR:-${WEIGHT_FILE}.lock}"
WEIGHT_LOCK_SLEEP_SECONDS="${WEIGHT_LOCK_SLEEP_SECONDS:-10}"

EXPERIMENTS="${EXPERIMENTS:-cntl p4k}"
YEARS="${YEARS:-1979-1993}"
VARIABLES="${VARIABLES:-pr rlut}"

TARGET_LAT_MIN="${TARGET_LAT_MIN:--30}"
TARGET_LAT_MAX="${TARGET_LAT_MAX:-30}"
GRID_TAG="${GRID_TAG:-PT20M_R02B08_hpz8_CDO}"

DRY_RUN="${DRY_RUN:-0}"
OVERWRITE="${OVERWRITE:-0}"
SLURM_ARRAY_MODE="${SLURM_ARRAY_MODE:-1}"

expand_items() {
  local token start stop value
  for token in "$@"; do
    if [[ "${token}" =~ ^[0-9]+-[0-9]+$ ]]; then
      start="${token%-*}"
      stop="${token#*-}"
      start=$((10#${start}))
      stop=$((10#${stop}))
      for ((value=start; value<=stop; value++)); do
        printf "%s\n" "${value}"
      done
    else
      printf "%s\n" "${token}"
    fi
  done
}

join_by() {
  local IFS="$1"
  shift
  printf "%s" "$*"
}

is_leap_year() {
  local year="$1"
  (( (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 ))
}

calendar_days_in_year() {
  local year="$1"
  if is_leap_year "${year}"; then
    printf "366"
  else
    printf "365"
  fi
}

days_in_month() {
  local year="$1"
  local month="$2"
  case "${month}" in
    1|3|5|7|8|10|12) printf "31" ;;
    4|6|9|11) printf "30" ;;
    2)
      if is_leap_year "${year}"; then
        printf "29"
      else
        printf "28"
      fi
      ;;
    *) echo "Invalid month: ${month}" >&2; return 2 ;;
  esac
}

date_label_for_day() {
  local year="$1"
  local day_of_year="$2"
  local month=1
  local remaining="${day_of_year}"
  local month_days

  while (( month <= 12 )); do
    month_days="$(days_in_month "${year}" "${month}")"
    if (( remaining <= month_days )); then
      printf "%04d%02d%02d" "${year}" "${month}" "${remaining}"
      return
    fi
    remaining=$((remaining - month_days))
    month=$((month + 1))
  done

  echo "Day ${day_of_year} is outside calendar year ${year}" >&2
  return 2
}

label_number() {
  local value="${1#-}"
  value="${value%.0}"
  value="${value//./p}"
  printf "%s" "${value}"
}

run_cmd() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf "+ "
    printf "%q " "$@"
    printf "\n"
  else
    "$@"
  fi
}

array_task_selected() {
  [[ -n "${SLURM_ARRAY_TASK_ID:-}" && "${SLURM_ARRAY_MODE}" == "1" ]]
}

experiment_label() {
  case "$1" in
    cntl) printf "CNTL" ;;
    p4k) printf "P4K" ;;
    4co2) printf "4CO2" ;;
    *) echo "Unknown experiment key: $1" >&2; return 2 ;;
  esac
}

experiment_dir() {
  case "$1" in
    cntl) printf "%s/LUMI_AMIP_R02B08_CNTL/public" "${SOURCE_ROOT}" ;;
    p4k) printf "%s/LUMI_AMIP_R02B08_P4K/public" "${SOURCE_ROOT}" ;;
    4co2) printf "%s/LUMI_AMIP_R02B08_4CO2/public" "${SOURCE_ROOT}" ;;
    *) echo "Unknown experiment key: $1" >&2; return 2 ;;
  esac
}

source_file() {
  local exp="$1"
  local year="$2"
  local label directory
  label="$(experiment_label "${exp}")"
  directory="$(experiment_dir "${exp}")"
  printf "%s/LUMI_AMIP_hpz8_%s_atm_PT20M_%s.nc" "${directory}" "${label}" "${year}"
}

region_label() {
  local lat_min="$1"
  local lat_max="$2"
  local south north
  south="$(label_number "${lat_min}")"
  north="$(label_number "${lat_max}")"
  if [[ "${lat_min}" == -* ]]; then
    south="${south}S"
  else
    south="${south}N"
  fi
  if [[ "${lat_max}" == -* ]]; then
    north="${north}S"
  else
    north="${north}N"
  fi
  printf "%s_%s" "${south}" "${north}"
}

output_file() {
  local exp="$1"
  local year="$2"
  local variable_tag="$3"
  local date_label="$4"
  local region
  local month
  region="$(region_label "${TARGET_LAT_MIN}" "${TARGET_LAT_MAX}")"
  month="${date_label:4:2}"
  printf "%s/%s/%s/%s/%s/%s_%s_%s_0p1deg_%s_%s.nc" \
    "${OUTPUT_DIR}" "${exp}" "${GRID_TAG}" "${year}" "${month}" \
    "${exp}" "${GRID_TAG}" "${variable_tag}" "${region}" "${date_label}"
}

ensure_cdo_weights() {
  local sample_file="$1"
  local lock_waited=0
  if [[ "${USE_WEIGHTS}" != "1" ]]; then
    return
  fi
  if [[ -s "${WEIGHT_FILE}" && "${OVERWRITE}" != "1" ]]; then
    echo "Using existing remap weights: ${WEIGHT_FILE}"
    return
  fi
  mkdir -p "$(dirname "${WEIGHT_FILE}")"

  while ! mkdir "${WEIGHT_LOCK_DIR}" 2>/dev/null; do
    if [[ -s "${WEIGHT_FILE}" && "${OVERWRITE}" != "1" ]]; then
      echo "Using existing remap weights: ${WEIGHT_FILE}"
      return
    fi
    lock_waited=$((lock_waited + WEIGHT_LOCK_SLEEP_SECONDS))
    echo "Waiting for remap weight lock: ${WEIGHT_LOCK_DIR} (${lock_waited}s)"
    sleep "${WEIGHT_LOCK_SLEEP_SECONDS}"
  done
  trap 'rmdir "${WEIGHT_LOCK_DIR}" 2>/dev/null || true' EXIT

  if [[ -s "${WEIGHT_FILE}" && "${OVERWRITE}" != "1" ]]; then
    echo "Using existing remap weights: ${WEIGHT_FILE}"
    rmdir "${WEIGHT_LOCK_DIR}" 2>/dev/null || true
    trap - EXIT
    return
  fi

  echo "Generating CDO bilinear weights: ${WEIGHT_FILE}"
  run_cmd \
    "${CDO}" -O -P "${CDO_THREADS}" \
    genbil,"${GRID_FILE}" \
    -selname,"${VARIABLE_CSV}" \
    -seltimestep,1 \
    "${sample_file}" \
    "${WEIGHT_FILE}"
  rmdir "${WEIGHT_LOCK_DIR}" 2>/dev/null || true
  trap - EXIT
}

count_timesteps() {
  local infile="$1"
  local year="$2"
  local ntime

  if [[ "${DRY_RUN}" == "1" ]]; then
    printf "%s" "$(($(calendar_days_in_year "${year}") * STEPS_PER_DAY))"
    return
  fi

  if ! ntime="$("${CDO}" -s ntime "${infile}")"; then
    echo "Could not read timestep count from: ${infile}" >&2
    return 1
  fi
  ntime="${ntime//[[:space:]]/}"
  if ! [[ "${ntime}" =~ ^[0-9]+$ ]]; then
    echo "Unexpected timestep count '${ntime}' from: ${infile}" >&2
    return 1
  fi
  printf "%s" "${ntime}"
}

run_day() {
  local exp="$1"
  local year="$2"
  local day_number="$3"
  local day_count="$4"
  local ntime="$5"
  local infile outfile tmpfile log_file date_label start_step stop_step
  local -a cmd
  infile="$(source_file "${exp}" "${year}")"
  date_label="$(date_label_for_day "${year}" "${day_number}")"
  start_step=$(((day_number - 1) * STEPS_PER_DAY + 1))
  stop_step=$((day_number * STEPS_PER_DAY))
  if (( stop_step > ntime )); then
    stop_step="${ntime}"
  fi
  outfile="$(output_file "${exp}" "${year}" "${VARIABLE_FILE_TAG}" "${date_label}")"
  tmpfile="${outfile}.tmp.$$"
  log_file="${LOG_DIR}/${exp}_${date_label}_cdo_$(date +%Y%m%d_%H%M%S).log"

  if [[ -s "${outfile}" && "${OVERWRITE}" != "1" ]]; then
    echo "Skip existing: ${outfile}"
    return
  fi

  mkdir -p "$(dirname "${outfile}")" "${LOG_DIR}"
  echo
  echo "[$(date '+%F %T')] ${exp^^} ${date_label} (${day_number}/${day_count})"
  echo "Input    : ${infile}"
  echo "Timesteps: ${start_step}/${stop_step}"
  echo "Output   : ${outfile}"
  echo "Log      : ${log_file}"

  if [[ "${USE_WEIGHTS}" == "1" ]]; then
    cmd=(
      "${CDO}" -O -P "${CDO_THREADS}" -f nc4 -z zip_"${COMPRESSION_LEVEL}"
      -remap,"${GRID_FILE}","${WEIGHT_FILE}"
      -selname,"${VARIABLE_CSV}"
      -seltimestep,"${start_step}/${stop_step}"
      "${infile}"
      "${tmpfile}"
    )
  else
    cmd=(
      "${CDO}" -O -P "${CDO_THREADS}" -f nc4 -z zip_"${COMPRESSION_LEVEL}"
      -remapbil,"${GRID_FILE}"
      -selname,"${VARIABLE_CSV}"
      -seltimestep,"${start_step}/${stop_step}"
      "${infile}"
      "${tmpfile}"
    )
  fi

  if [[ "${DRY_RUN}" == "1" ]]; then
    run_cmd "${cmd[@]}"
    printf "+ mv %q %q\n" "${tmpfile}" "${outfile}"
  else
    rm -f "${tmpfile}"
    if ! "${cmd[@]}" 2>&1 | tee "${log_file}"; then
      rm -f "${tmpfile}"
      echo "CDO failed for ${exp^^} ${date_label}; see ${log_file}" >&2
      return 1
    fi
    if ! ncdump -h "${tmpfile}" >/dev/null 2>&1; then
      rm -f "${tmpfile}"
      echo "Invalid NetCDF output for ${exp^^} ${date_label}; see ${log_file}" >&2
      return 1
    fi
    mv "${tmpfile}" "${outfile}"
  fi
}

run_year() {
  local exp="$1"
  local year="$2"
  local infile ntime day_count day_number
  infile="$(source_file "${exp}" "${year}")"

  if [[ ! -f "${infile}" ]]; then
    echo "Missing input, skip: ${infile}"
    return
  fi

  if ! ntime="$(count_timesteps "${infile}" "${year}")"; then
    return 1
  fi
  if (( ntime == 0 )); then
    echo "No timesteps, skip: ${infile}"
    return
  fi
  if (( ntime % STEPS_PER_DAY != 0 )); then
    echo "Warning: ${exp^^} ${year} has ${ntime} timesteps, not a multiple of ${STEPS_PER_DAY}; last daily file will be partial." >&2
  fi

  day_count=$(((ntime + STEPS_PER_DAY - 1) / STEPS_PER_DAY))
  echo
  echo "${exp^^} ${year}: ${ntime} timesteps -> ${day_count} daily files"

  for ((day_number=1; day_number<=day_count; day_number++)); do
    run_day "${exp}" "${year}" "${day_number}" "${day_count}" "${ntime}"
  done
}

read -r -a EXPERIMENT_ARRAY <<< "${EXPERIMENTS}"
read -r -a YEAR_TOKENS <<< "${YEARS}"
read -r -a VARIABLE_ARRAY <<< "${VARIABLES}"
mapfile -t YEAR_ARRAY < <(expand_items "${YEAR_TOKENS[@]}")

if ! [[ "${STEPS_PER_DAY}" =~ ^[0-9]+$ ]] || (( STEPS_PER_DAY <= 0 )); then
  echo "STEPS_PER_DAY must be a positive integer, got: ${STEPS_PER_DAY}" >&2
  exit 2
fi

VARIABLE_CSV="$(join_by , "${VARIABLE_ARRAY[@]}")"
VARIABLE_FILE_TAG="$(join_by _ "${VARIABLE_ARRAY[@]}")"

if (( ${#EXPERIMENT_ARRAY[@]} == 0 )); then
  echo "EXPERIMENTS must contain at least one experiment key." >&2
  exit 2
fi
if (( ${#YEAR_ARRAY[@]} == 0 )); then
  echo "YEARS must contain at least one year." >&2
  exit 2
fi

SELECTED_EXPERIMENTS=("${EXPERIMENT_ARRAY[@]}")
SELECTED_YEARS=("${YEAR_ARRAY[@]}")
array_task_label="disabled"

if array_task_selected; then
  task_id=$((10#${SLURM_ARRAY_TASK_ID}))
  n_years=${#YEAR_ARRAY[@]}
  n_experiments=${#EXPERIMENT_ARRAY[@]}
  total_tasks=$((n_years * n_experiments))

  if (( task_id < 0 || task_id >= total_tasks )); then
    echo "Slurm array task ${task_id} is outside configured range 0-$((total_tasks - 1)); nothing to do."
    exit 0
  fi

  exp_index=$((task_id / n_years))
  year_index=$((task_id % n_years))
  SELECTED_EXPERIMENTS=("${EXPERIMENT_ARRAY[exp_index]}")
  SELECTED_YEARS=("${YEAR_ARRAY[year_index]}")
  array_task_label="${SLURM_ARRAY_TASK_ID}/${total_tasks}"
fi

mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}"

echo "CDO MCS preprocessing"
echo "  experiments : ${EXPERIMENT_ARRAY[*]}"
echo "  years       : ${YEAR_ARRAY[*]}"
echo "  selected exp: ${SELECTED_EXPERIMENTS[*]}"
echo "  selected yrs: ${SELECTED_YEARS[*]}"
echo "  array task  : ${array_task_label}"
echo "  variables   : ${VARIABLE_ARRAY[*]}"
echo "  steps/day   : ${STEPS_PER_DAY}"
echo "  cdo         : ${CDO}"
echo "  cdo threads : ${CDO_THREADS}"
echo "  slurm job   : ${SLURM_JOB_ID:-none}"
echo "  slurm cpus  : ${SLURM_CPUS_PER_TASK:-none}"
echo "  grid        : ${GRID_FILE}"
echo "  weights     : ${WEIGHT_FILE} (USE_WEIGHTS=${USE_WEIGHTS})"
echo "  output      : ${OUTPUT_DIR}"
echo "  logs        : ${LOG_DIR}"
echo "  overwrite   : ${OVERWRITE}"
echo "  dry_run     : ${DRY_RUN}"

first_exp="${SELECTED_EXPERIMENTS[0]}"
first_year="${SELECTED_YEARS[0]}"
sample="$(source_file "${first_exp}" "${first_year}")"
ensure_cdo_weights "${sample}"

for exp in "${SELECTED_EXPERIMENTS[@]}"; do
  for year in "${SELECTED_YEARS[@]}"; do
    run_year "${exp}" "${year}"
  done
done

echo
echo "Done. Output root: ${OUTPUT_DIR}"
