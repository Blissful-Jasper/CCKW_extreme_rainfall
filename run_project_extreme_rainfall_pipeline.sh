#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/m301257_matplotlib}"


#####
#####
# MODEL_LEVEL_VARS="ua va hus ta wa" \
# SINGLE_LEVEL_GROUPS="wind:ua,va hus:hus temp:ta omega:wa" \
# ./run_project_extreme_rainfall_pipeline.sh
##
####
label_number() {
  local value="${1#-}"
  value="${value%.0}"
  value="${value//./p}"
  printf "%s" "${value}"
}

join_by() {
  local IFS="$1"
  shift
  printf "%s" "$*"
}

array_contains() {
  local needle="$1"
  shift
  local item
  for item in "$@"; do
    [[ "${item}" == "${needle}" ]] && return 0
  done
  return 1
}

unique_list() {
  local item
  declare -A seen=()
  for item in "$@"; do
    [[ -z "${item}" ]] && continue
    if [[ -z "${seen[${item}]+x}" ]]; then
      printf "%s\n" "${item}"
      seen["${item}"]=1
    fi
  done
}

path_from_template() {
  local template="$1"
  local var_name="$2"
  local exp_name="$3"
  local exp_upper="${exp_name^^}"
  template="${template//\{var\}/${var_name}}"
  template="${template//\{exp\}/${exp_name}}"
  template="${template//\{EXP\}/${exp_upper}}"
  printf "%s" "${template}"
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

PYTHON="${PYTHON:-/home/m/m301257/.conda/envs/xianpu/bin/python}"
PROJECT_DIR="${PROJECT_DIR:-/work/mh1498/m301257/code_extreme_event}"
BASE_DIR="${BASE_DIR:-/work/mh1498/m301257}"
DRY_RUN="${DRY_RUN:-0}"

# Edit this block when changing variables or target domains.
read -r -a EXPERIMENTS <<< "${EXPERIMENTS:-cntl p4k}"
read -r -a MODEL_LEVEL_VARS <<< "${MODEL_LEVEL_VARS:-ua va hus}"
read -r -a PLAIN_3D_VARS <<< "${PLAIN_3D_VARS:-pr}"
PRESSURE_VAR="${PRESSURE_VAR:-pfull}"
read -r -a PRESSURE_LEVELS <<< "${PRESSURE_LEVELS:-850}"
SINGLE_LEVEL_PLEV="${SINGLE_LEVEL_PLEV:-850}"

TARGET_LAT_MIN="${TARGET_LAT_MIN:--30}"
TARGET_LAT_MAX="${TARGET_LAT_MAX:-30}"
TARGET_LON_MIN="${TARGET_LON_MIN:-0}"
TARGET_LON_MAX="${TARGET_LON_MAX:-358}"
TARGET_STEP="${TARGET_STEP:-2}"
GRID_MINMAX_LAT="${GRID_MINMAX_LAT:-36}"
LAT_LABEL="${LAT_LABEL:-lat$(label_number "${TARGET_LAT_MAX}")}"
SINGLE_LEVEL_PLEV_LABEL="$(label_number "${SINGLE_LEVEL_PLEV}")"

# Comma-separated variable groups become output folders:
#   wind:ua,va -> data/wind_850hpa_lat30/ua_850hpa_cntl_lat30.nc
#   hus:hus    -> data/hus_850hpa_lat30/hus_850hpa_cntl_lat30.nc
read -r -a SINGLE_LEVEL_GROUPS <<< "${SINGLE_LEVEL_GROUPS:-wind:ua,va hus:hus}"

RAIN_VAR="${RAIN_VAR:-pr}"
RAIN_PATH_TEMPLATE="${RAIN_PATH_TEMPLATE:-}"
if [[ -z "${RAIN_PATH_TEMPLATE}" ]]; then
  RAIN_PATH_TEMPLATE="${BASE_DIR}/processed_data_lat_30/2d_layers/{var}_{exp}/{var}_2deg_interp.nc"
fi
PLOT_WIND_GROUP="${PLOT_WIND_GROUP:-wind}"
PLOT_U_VAR="${PLOT_U_VAR:-ua}"
PLOT_V_VAR="${PLOT_V_VAR:-va}"

FIG_DIR="${FIG_DIR:-${PROJECT_DIR}/figures/plot_extreme_rainfall_spatial_distribution}"
LAYER_DIR="${LAYER_DIR:-${PROJECT_DIR}/data/model_layers_${LAT_LABEL}}"
MODEL_LEVEL_DIR="${MODEL_LEVEL_DIR:-${PROJECT_DIR}/data/model_levels_${LAT_LABEL}}"
PRESSURE_INTERP_DIR="${PRESSURE_INTERP_DIR:-${PROJECT_DIR}/data/pressure_levels_${LAT_LABEL}}"
SEASONAL_FIELD_DIR="${SEASONAL_FIELD_DIR:-${PROJECT_DIR}/data/seasonal_fields}"

SCRIPT_DIR="${PROJECT_DIR}/scripts"
PREPROCESS_SCRIPT="${SCRIPT_DIR}/preprocess_lat30_wind_pressure.py"
INTERP_SCRIPT="${SCRIPT_DIR}/interpolate_to_pressure_levels.py"
STANDARDIZE_850_SCRIPT="${SCRIPT_DIR}/standardize_850hpa_wind_files.py"
PLOT_SCRIPT="${SCRIPT_DIR}/plot_extreme_rainfall_spatial_distribution.py"
DIFF_SCRIPT="${SCRIPT_DIR}/build_p4k_cntl_difference.py"

DASK_NUM_WORKERS="${DASK_NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-8}}"
TIME_BATCH_SIZE="${TIME_BATCH_SIZE:-730}"
LEVEL_PARALLELISM="${LEVEL_PARALLELISM:-4}"
DASK_INNER_SCHEDULER="${DASK_INNER_SCHEDULER:-synchronous}"
DASK_INNER_WORKERS="${DASK_INNER_WORKERS:-1}"

single_level_group_dir() {
  local group_name="$1"
  printf "%s/data/%s_%shpa_%s" "${PROJECT_DIR}" "${group_name}" "${SINGLE_LEVEL_PLEV_LABEL}" "${LAT_LABEL}"
}

single_level_file() {
  local group_name="$1"
  local var_name="$2"
  local exp_name="$3"
  printf "%s/%s_%shpa_%s_%s.nc" \
    "$(single_level_group_dir "${group_name}")" \
    "${var_name}" \
    "${SINGLE_LEVEL_PLEV_LABEL}" \
    "${exp_name}" \
    "${LAT_LABEL}"
}

has_vertical_dimension() {
  local path="$1"
  local var_name="$2"
  [[ -f "${path}" ]] || return 1
  "${PYTHON}" -c '
import sys
import xarray as xr

path, var_name = sys.argv[1:3]
with xr.open_dataset(path) as ds:
    if var_name in ds.data_vars:
        da = ds[var_name]
    elif len(ds.data_vars) == 1:
        da = ds[next(iter(ds.data_vars))]
    else:
        sys.exit(1)
    sys.exit(0 if any("level" in dim for dim in da.dims) else 2)
' "${path}" "${var_name}"
}

detect_pressure_interp_vars() {
  PRESSURE_INTERP_VARS=()
  local var_name exp_name path can_interp

  if [[ "${DRY_RUN}" == "1" ]]; then
    for var_name in "${MODEL_LEVEL_VARS[@]}"; do
      [[ "${var_name}" == "${PRESSURE_VAR}" ]] && continue
      PRESSURE_INTERP_VARS+=("${var_name}")
    done
    return
  fi

  for var_name in "${MODEL_LEVEL_VARS[@]}"; do
    [[ "${var_name}" == "${PRESSURE_VAR}" ]] && continue
    can_interp=1
    for exp_name in "${EXPERIMENTS[@]}"; do
      path="${MODEL_LEVEL_DIR}/${exp_name}/${var_name}_all_levels.nc"
      if ! has_vertical_dimension "${path}" "${var_name}"; then
        echo "Skip pressure interpolation for ${var_name}: no model-level dimension found in ${path}"
        can_interp=0
        break
      fi
    done
    if [[ "${can_interp}" == "1" ]]; then
      PRESSURE_INTERP_VARS+=("${var_name}")
    fi
  done
}

filter_interp_vars() {
  FILTERED_GROUP_VARS=()
  local var_name
  for var_name in "$@"; do
    if array_contains "${var_name}" "${PRESSURE_INTERP_VARS[@]}"; then
      FILTERED_GROUP_VARS+=("${var_name}")
    else
      echo "Skip single-level output for ${var_name}: it was not pressure-interpolated."
    fi
  done
}

standardize_single_level_groups() {
  local group_spec group_name vars_csv vars_string output_dir
  local -a group_vars

  for group_spec in "${SINGLE_LEVEL_GROUPS[@]}"; do
    group_name="${group_spec%%:*}"
    vars_csv="${group_spec#*:}"
    [[ -z "${group_name}" || -z "${vars_csv}" || "${group_spec}" != *:* ]] && continue

    vars_string="${vars_csv//,/ }"
    read -r -a group_vars <<< "${vars_string}"
    filter_interp_vars "${group_vars[@]}"
    ((${#FILTERED_GROUP_VARS[@]} == 0)) && continue

    output_dir="$(single_level_group_dir "${group_name}")"
    mkdir -p "${output_dir}"
    run_cmd "${PYTHON}" "${STANDARDIZE_850_SCRIPT}" \
      --input-dir "${PRESSURE_INTERP_DIR}" \
      --output-dir "${output_dir}" \
      --variables "${FILTERED_GROUP_VARS[@]}" \
      --experiments "${EXPERIMENTS[@]}" \
      --plev "${SINGLE_LEVEL_PLEV}" \
      --lat-label "${LAT_LABEL}"
  done
}

run_rainfall_plot() {
  local exp_name="$1"
  local exp_upper="${exp_name^^}"
  local pr_path u_path v_path

  pr_path="$(path_from_template "${RAIN_PATH_TEMPLATE}" "${RAIN_VAR}" "${exp_name}")"
  u_path="$(single_level_file "${PLOT_WIND_GROUP}" "${PLOT_U_VAR}" "${exp_name}")"
  v_path="$(single_level_file "${PLOT_WIND_GROUP}" "${PLOT_V_VAR}" "${exp_name}")"

  if [[ "${DRY_RUN}" != "1" ]]; then
    if [[ ! -f "${pr_path}" ]]; then
      echo "Skip ${exp_upper} plot: missing rainfall input ${pr_path}"
      return
    fi
    if [[ ! -f "${u_path}" || ! -f "${v_path}" ]]; then
      echo "Skip ${exp_upper} plot: missing wind input ${u_path} or ${v_path}"
      return
    fi
  fi

  echo
  echo "[plot] Computing ${exp_upper} seasonal rainfall percentiles and ${SINGLE_LEVEL_PLEV} hPa winds..."
  run_cmd "${PYTHON}" "${PLOT_SCRIPT}" \
    --pr-path "${pr_path}" \
    --pr-var "${RAIN_VAR}" \
    --u-path "${u_path}" \
    --u-var "${PLOT_U_VAR}" \
    --v-path "${v_path}" \
    --v-var "${PLOT_V_VAR}" \
    --plev "$(awk "BEGIN {print ${SINGLE_LEVEL_PLEV} * 100}")" \
    --output-dir "${FIG_DIR}" \
    --fields-dir "${SEASONAL_FIELD_DIR}" \
    --fields-name "seasonal_rainfall_wind_${exp_name}_full_domain_fields.nc" \
    --p99-fields-name "seasonal_rainfall_p99_${exp_name}_full_domain_fields.nc" \
    --output-name "figure1_style_seasonal_rainfall_wind_icon_${exp_name}.png" \
    --scheduler threads \
    --workers auto \
    --threads-per-worker 4 \
    --dpi 300
}

mkdir -p "${FIG_DIR}" "${LAYER_DIR}" "${MODEL_LEVEL_DIR}" "${PRESSURE_INTERP_DIR}" "${SEASONAL_FIELD_DIR}"
for group_spec in "${SINGLE_LEVEL_GROUPS[@]}"; do
  group_name="${group_spec%%:*}"
  [[ -n "${group_name}" && "${group_name}" != "${group_spec}" ]] && mkdir -p "$(single_level_group_dir "${group_name}")"
done

mapfile -t PREPROCESS_VARS < <(unique_list "${PRESSURE_VAR}" "${MODEL_LEVEL_VARS[@]}")

echo "Project output directory: ${PROJECT_DIR}"
echo "Experiments: $(join_by ' ' "${EXPERIMENTS[@]}")"
echo "Model-level variables: $(join_by ' ' "${MODEL_LEVEL_VARS[@]}")"
echo "Plain 3-D variables without pressure interpolation: $(join_by ' ' "${PLAIN_3D_VARS[@]}")"
echo "Pressure coordinate variable: ${PRESSURE_VAR}"
echo "Pressure levels to interpolate: $(join_by ' ' "${PRESSURE_LEVELS[@]}") hPa"
echo "Single-level output: ${SINGLE_LEVEL_PLEV} hPa, label ${LAT_LABEL}"
echo "Model-level layer output: ${LAYER_DIR}"
echo "Merged model-level output: ${MODEL_LEVEL_DIR}"
echo "Pressure-level output: ${PRESSURE_INTERP_DIR}"
echo "Seasonal diagnostic field output: ${SEASONAL_FIELD_DIR}"
echo "Figure image output: ${FIG_DIR}"
echo "Preprocess level parallelism: ${LEVEL_PARALLELISM}"
echo "Preprocess time batch size: ${TIME_BATCH_SIZE}"

if ((${#MODEL_LEVEL_VARS[@]} > 0)); then
  echo
  echo "[data] Building ${LAT_LABEL} model-level files for variables: $(join_by ' ' "${PREPROCESS_VARS[@]}")"
  run_cmd "${PYTHON}" "${PREPROCESS_SCRIPT}" \
    --variables "${PREPROCESS_VARS[@]}" \
    --experiments "${EXPERIMENTS[@]}" \
    --layer-dir "${LAYER_DIR}" \
    --output-dir "${MODEL_LEVEL_DIR}" \
    --target-lat-min "${TARGET_LAT_MIN}" \
    --target-lat-max "${TARGET_LAT_MAX}" \
    --target-lon-min "${TARGET_LON_MIN}" \
    --target-lon-max "${TARGET_LON_MAX}" \
    --target-step "${TARGET_STEP}" \
    --grid-minmax-lat "${GRID_MINMAX_LAT}" \
    --time-batch-size "${TIME_BATCH_SIZE}" \
    --scheduler threads \
    --num-workers "${DASK_NUM_WORKERS}" \
    --level-parallelism "${LEVEL_PARALLELISM}" \
    --inner-scheduler "${DASK_INNER_SCHEDULER}" \
    --inner-workers "${DASK_INNER_WORKERS}"

  detect_pressure_interp_vars
else
  PRESSURE_INTERP_VARS=()
  echo
  echo "[data] No model-level variables configured; skipping model-level extraction and pressure interpolation."
fi

if ((${#PRESSURE_INTERP_VARS[@]} > 0)); then
  echo
  echo "[data] Interpolating variables to pressure levels: $(join_by ' ' "${PRESSURE_INTERP_VARS[@]}")"
  run_cmd "${PYTHON}" "${INTERP_SCRIPT}" \
    --var "${PRESSURE_INTERP_VARS[@]}" \
    --experiments "${EXPERIMENTS[@]}" \
    --plev "${PRESSURE_LEVELS[@]}" \
    --data-dir "${MODEL_LEVEL_DIR}" \
    --output-dir "${PRESSURE_INTERP_DIR}" \
    --lat-range "${TARGET_LAT_MIN}" "${TARGET_LAT_MAX}" \
    --pressure-var "${PRESSURE_VAR}"

  echo
  echo "[data] Writing explicit ${SINGLE_LEVEL_PLEV} hPa files by variable group..."
  standardize_single_level_groups
else
  echo
  echo "[data] No variables with model-level dimensions were detected; skipping pressure interpolation."
fi

for exp_name in "${EXPERIMENTS[@]}"; do
  run_rainfall_plot "${exp_name}"
done

if array_contains "cntl" "${EXPERIMENTS[@]}" && array_contains "p4k" "${EXPERIMENTS[@]}"; then
  echo
  echo "[plot] Building P4K-CNTL difference fields..."
  run_cmd "${PYTHON}" "${DIFF_SCRIPT}" \
    --cntl-fields "${SEASONAL_FIELD_DIR}/seasonal_rainfall_wind_cntl_full_domain_fields.nc" \
    --p4k-fields "${SEASONAL_FIELD_DIR}/seasonal_rainfall_wind_p4k_full_domain_fields.nc" \
    --output "${SEASONAL_FIELD_DIR}/seasonal_rainfall_wind_p4k_minus_cntl_fields.nc" \
    --cntl-p99-output "${SEASONAL_FIELD_DIR}/seasonal_rainfall_p99_cntl_full_domain_fields.nc" \
    --p4k-p99-output "${SEASONAL_FIELD_DIR}/seasonal_rainfall_p99_p4k_full_domain_fields.nc"
else
  echo
  echo "[plot] Skipping P4K-CNTL difference fields because cntl and p4k are not both configured."
fi

echo
echo "Done. Project-local outputs are under:"
echo "  ${MODEL_LEVEL_DIR}"
echo "  ${PRESSURE_INTERP_DIR}"
for group_spec in "${SINGLE_LEVEL_GROUPS[@]}"; do
  group_name="${group_spec%%:*}"
  [[ -n "${group_name}" && "${group_name}" != "${group_spec}" ]] && echo "  $(single_level_group_dir "${group_name}")"
done
echo "  ${SEASONAL_FIELD_DIR}"
echo "  ${FIG_DIR}"
