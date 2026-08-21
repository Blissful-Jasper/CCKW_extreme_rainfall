#!/usr/bin/env bash
#SBATCH -A mh1498
#SBATCH -J MCS_HP8_PT20M
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --exclusive
#SBATCH --array=0-2
#SBATCH --mail-user=xianpu.ji@mpimet.mpg.de
#SBATCH --mail-type=END
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/slurm/log_mcs_healpix8_pt20m_%A_%a.log

set -euo pipefail

date

PROJECT_DIR="${PROJECT_DIR:-/work/mh1498/m301257/code_extreme_event}"
RUN_SCRIPT="${RUN_SCRIPT:-${PROJECT_DIR}/slurm/run_mcs_tbpf_mcsmip.py}"
CONFIG_FILE="${CONFIG_FILE:-${PROJECT_DIR}/slurm/config_mcs_tbpf_scream_healpix8.yml}"
OUTPUT_BASE="${OUTPUT_BASE:-${PROJECT_DIR}/data/mcs_tracking/healpix8_pt20m}"
CONDA_ENV="${CONDA_ENV:-/home/m/m301257/.conda/envs/xianpu}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_ENV}/bin/python}"
DASK_BIN="${DASK_BIN:-${CONDA_ENV}/bin/dask}"
DASK_INTERFACE="${DASK_INTERFACE:-ib0}"
CDO_BIN="${CDO_BIN:-/sw/spack-levante/cdo-2.5.0-2y3oih/bin/cdo}"
CDO_THREADS="${CDO_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
COMPRESSION_LEVEL="${COMPRESSION_LEVEL:-4}"
PREPARE_HOURLY="${PREPARE_HOURLY:-1}"
PREPARE_ONLY="${PREPARE_ONLY:-0}"
SOURCE_ROOT="${SOURCE_ROOT:-/work/mh1570/C5/experiments}"
HOURLY_CACHE_BASE="${HOURLY_CACHE_BASE:-${PROJECT_DIR}/data/mcs_tracking/healpix8_hourly_inputs}"
YEARS="${YEARS:-1980-1993}"
WALLTIME_SECONDS="${WALLTIME_SECONDS:-28800}"
RESUBMIT_MARGIN_SECONDS="${RESUBMIT_MARGIN_SECONDS:-1800}"
WALLTIME_TIMER="${WALLTIME_TIMER:-1}"
CHAIN_STAGE="${CHAIN_STAGE:-auto}"
CHAIN_RESUBMIT="${CHAIN_RESUBMIT:-1}"
AUTO_TRACK_AFTER_PREPARE="${AUTO_TRACK_AFTER_PREPARE:-1}"
DASK_WORKER_MEMORY_LIMIT="${DASK_WORKER_MEMORY_LIMIT:-6GiB}"
STARTDATE="${STARTDATE:-}"
ENDDATE="${ENDDATE:-}"
SCRIPT_PATH="${SCRIPT_PATH:-$(readlink -f "${BASH_SOURCE[0]}")}" 

EXPERIMENT_KEYS=(cntl p4k 4co2)
task_id="${SLURM_ARRAY_TASK_ID:-0}"
experiment_key="${EXPERIMENT_KEYS[$task_id]}"

case "${CHAIN_STAGE}" in
    auto) ;;
    prepare)
        PREPARE_HOURLY=1
        PREPARE_ONLY=1
        ;;
    idfeature|track)
        PREPARE_HOURLY=0
        PREPARE_ONLY=0
        ;;
    downstream)
        PREPARE_HOURLY=0
        PREPARE_ONLY=0
        ;;
    *)
        echo "Unknown CHAIN_STAGE=${CHAIN_STAGE}; use auto, prepare, idfeature, or downstream" >&2
        exit 2
        ;;
esac

if [[ "${CHAIN_STAGE}" == "auto" ]]; then
    if [[ "${PREPARE_ONLY}" == "1" || "${PREPARE_HOURLY}" == "1" ]]; then
        current_stage="prepare"
    else
        current_stage="track"
    fi
else
    if [[ "${CHAIN_STAGE}" == "track" ]]; then
        current_stage="idfeature"
    else
        current_stage="${CHAIN_STAGE}"
    fi
fi

ntasks=$((${SLURM_NNODES:-1} * ${SLURM_NTASKS_PER_NODE:-1}))
scheduler_dir="${SCRATCH:-/tmp}"
random_str="$(printf "%s_%s_%s" "${SLURM_JOB_ID:-manual}" "${task_id}" "${RANDOM}" | md5sum | head -c 10)"
scheduler_file="${scheduler_dir}/scheduler_mcs_${experiment_key}_${random_str}.json"
dask_pid=""
worker_pid=""
timer_pid=""
active_child_pid=""
active_child_name=""
resubmit_requested=0
resubmit_submitted=0

mkdir -p "${OUTPUT_BASE}/${experiment_key}" "${PROJECT_DIR}/logs/mcs_tracking"
rm -f "${scheduler_file}"

echo "Experiment key : ${experiment_key}"
echo "Run script     : ${RUN_SCRIPT}"
echo "Config file    : ${CONFIG_FILE}"
echo "Output base    : ${OUTPUT_BASE}"
echo "Scheduler file : ${scheduler_file}"
echo "Total tasks    : ${ntasks}"
echo "Tasks per node : ${SLURM_NTASKS_PER_NODE}"
echo "Python         : ${PYTHON_BIN}"
echo "Dask           : ${DASK_BIN}"
echo "Dask interface : ${DASK_INTERFACE}"
echo "CDO            : ${CDO_BIN}"
echo "Hourly cache   : ${HOURLY_CACHE_BASE}"
echo "Prepare only   : ${PREPARE_ONLY}"
echo "Chain stage    : ${CHAIN_STAGE} (current=${current_stage})"
echo "Chain resubmit : ${CHAIN_RESUBMIT}"
echo "Auto track     : ${AUTO_TRACK_AFTER_PREPARE}"
echo "Wall timer     : ${WALLTIME_TIMER} (${WALLTIME_SECONDS}s, margin ${RESUBMIT_MARGIN_SECONDS}s)"
echo "Dask memory    : ${DASK_WORKER_MEMORY_LIMIT} per worker"
echo "Date override  : ${STARTDATE:-full range} to ${ENDDATE:-full range}"
echo "Script path    : ${SCRIPT_PATH}"

export PATH="${CONDA_ENV}/bin:${PATH}"

export DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT="${DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT:-3600s}"
export DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP="${DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP:-3600s}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

expand_years() {
    local token start stop year
    for token in "$@"; do
        if [[ "${token}" =~ ^[0-9]+-[0-9]+$ ]]; then
            start="${token%-*}"
            stop="${token#*-}"
            for ((year=start; year<=stop; year++)); do
                printf "%s\n" "${year}"
            done
        else
            printf "%s\n" "${token}"
        fi
    done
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

hourly_file() {
    local exp="$1"
    local year="$2"
    local label
    label="$(experiment_label "${exp}")"
    printf "%s/%s/LUMI_AMIP_hpz8_%s_atm_hourly_%s.nc" \
        "${HOURLY_CACHE_BASE}" "${exp}" "${label}" "${year}"
}

submit_followup() {
    local mode="$1"
    local reason="$2"
    local export_vars jobid
    local -a sbatch_args

    if [[ "${CHAIN_RESUBMIT}" != "1" ]]; then
        echo "CHAIN_RESUBMIT=${CHAIN_RESUBMIT}; not submitting follow-up job (${reason})."
        return 0
    fi
    if [[ "${resubmit_submitted}" == "1" ]]; then
        echo "Follow-up job already submitted; not submitting another one (${reason})."
        return 0
    fi
    if ! command -v sbatch >/dev/null 2>&1; then
        echo "sbatch not found; cannot submit follow-up job (${reason})." >&2
        return 1
    fi

    case "${mode}" in
        prepare)
            export_vars="ALL,CHAIN_STAGE=prepare,PREPARE_HOURLY=1,PREPARE_ONLY=1,CHAIN_RESUBMIT=${CHAIN_RESUBMIT},AUTO_TRACK_AFTER_PREPARE=${AUTO_TRACK_AFTER_PREPARE}"
            ;;
        idfeature|track)
            export_vars="ALL,CHAIN_STAGE=idfeature,PREPARE_HOURLY=0,PREPARE_ONLY=0,CHAIN_RESUBMIT=${CHAIN_RESUBMIT},AUTO_TRACK_AFTER_PREPARE=${AUTO_TRACK_AFTER_PREPARE}"
            ;;
        downstream)
            export_vars="ALL,CHAIN_STAGE=downstream,PREPARE_HOURLY=0,PREPARE_ONLY=0,CHAIN_RESUBMIT=${CHAIN_RESUBMIT},AUTO_TRACK_AFTER_PREPARE=${AUTO_TRACK_AFTER_PREPARE}"
            ;;
        *)
            echo "Unknown follow-up mode: ${mode}" >&2
            return 2
            ;;
    esac

    sbatch_args=(--parsable --export="${export_vars}")
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        sbatch_args+=(--dependency="afterany:${SLURM_JOB_ID}")
    fi
    if [[ -n "${SLURM_JOB_NUM_NODES:-}" ]]; then
        sbatch_args+=(--nodes="${SLURM_JOB_NUM_NODES}")
    fi
    if [[ -n "${SLURM_NTASKS_PER_NODE:-}" ]]; then
        sbatch_args+=(--ntasks-per-node="${SLURM_NTASKS_PER_NODE}")
    fi
    if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
        sbatch_args+=(--cpus-per-task="${SLURM_CPUS_PER_TASK}")
    fi
    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        sbatch_args+=(--array="${SLURM_ARRAY_TASK_ID}")
    fi

    if jobid="$(sbatch "${sbatch_args[@]}" "${SCRIPT_PATH}")"; then
        resubmit_submitted=1
        echo "Submitted ${mode} follow-up job ${jobid} (${reason})."
    else
        echo "Failed to submit ${mode} follow-up job (${reason})." >&2
        return 1
    fi
}

on_usr1() {
    echo "[$(date '+%F %T')] Received USR1 walltime warning."
    resubmit_requested=1
    submit_followup "${current_stage}" "walltime warning"
    if [[ -n "${active_child_pid}" ]] && kill -0 "${active_child_pid}" 2>/dev/null; then
        echo "Stopping ${active_child_name} (pid ${active_child_pid}) so the next job can resume cleanly."
        kill "${active_child_pid}" 2>/dev/null || true
    fi
}

start_walltime_timer() {
    local sleep_seconds

    if [[ "${WALLTIME_TIMER}" != "1" ]]; then
        echo "Internal walltime timer disabled."
        return 0
    fi
    if (( WALLTIME_SECONDS <= RESUBMIT_MARGIN_SECONDS )); then
        echo "Internal walltime timer disabled because WALLTIME_SECONDS <= RESUBMIT_MARGIN_SECONDS." >&2
        return 0
    fi

    sleep_seconds=$((WALLTIME_SECONDS - RESUBMIT_MARGIN_SECONDS))
    (
        sleep "${sleep_seconds}"
        kill -USR1 "$$" 2>/dev/null || true
    ) &
    timer_pid=$!
    echo "Internal walltime timer started: will request continuation after ${sleep_seconds}s."
}

run_interruptible() {
    active_child_name="$1"
    shift
    "$@" &
    active_child_pid=$!

    local status
    while true; do
        set +e
        wait "${active_child_pid}"
        status=$?
        set -e
        if kill -0 "${active_child_pid}" 2>/dev/null; then
            continue
        fi
        break
    done

    active_child_pid=""
    active_child_name=""
    return "${status}"
}

hourly_cache_complete() {
    local exp="$1"
    local year outfile missing=0
    local -a year_tokens year_array
    read -r -a year_tokens <<< "${YEARS}"
    mapfile -t year_array < <(expand_years "${year_tokens[@]}")

    for year in "${year_array[@]}"; do
        outfile="$(hourly_file "${exp}" "${year}")"
        if [[ ! -s "${outfile}" ]]; then
            echo "Missing hourly cache: ${outfile}"
            missing=1
        fi
    done

    if [[ "${missing}" == "0" ]]; then
        echo "Hourly cache complete for ${exp}: ${YEARS}"
        return 0
    fi
    return 1
}

prepare_hourly_cache() {
    local exp="$1"
    local year infile outfile tmpfile status
    local -a year_tokens year_array
    read -r -a year_tokens <<< "${YEARS}"
    mapfile -t year_array < <(expand_years "${year_tokens[@]}")
    mkdir -p "${HOURLY_CACHE_BASE}/${exp}"

    for year in "${year_array[@]}"; do
        infile="$(source_file "${exp}" "${year}")"
        outfile="$(hourly_file "${exp}" "${year}")"
        tmpfile="${outfile}.tmp.$$"

        if [[ ! -f "${infile}" ]]; then
            echo "Missing PT20M source, cannot build hourly cache: ${infile}" >&2
            exit 1
        fi
        if [[ -s "${outfile}" ]]; then
            echo "Hourly cache exists: ${outfile}"
            continue
        fi
        if [[ "${resubmit_requested}" == "1" ]]; then
            echo "Follow-up already requested; leaving remaining years for the next job."
            return 99
        fi

        echo "Building hourly cache for ${exp} ${year}: ${outfile}"
        rm -f "${tmpfile}"
        set +e
        run_interruptible "CDO hourly cache ${exp} ${year}" \
            "${CDO_BIN}" -O -P "${CDO_THREADS}" -f nc4 -z zip_"${COMPRESSION_LEVEL}" \
            --timestat_date first \
            -hourmean \
            -selname,pr,rlut \
            "${infile}" \
            "${tmpfile}"
        status=$?
        set -e
        if [[ "${status}" != "0" ]]; then
            rm -f "${tmpfile}"
            if [[ "${resubmit_requested}" == "1" ]]; then
                echo "Interrupted while building ${outfile}; next job will retry this year."
                return 99
            fi
            echo "CDO failed while building ${outfile}" >&2
            return "${status}"
        fi
        if ! ncdump -h "${tmpfile}" >/dev/null 2>&1; then
            rm -f "${tmpfile}"
            echo "Invalid NetCDF output, refusing to finalize: ${tmpfile}" >&2
            return 1
        fi
        mv "${tmpfile}" "${outfile}"
    done
}

cleanup() {
    echo "Cleaning up scheduler..."
    if [[ -n "${timer_pid:-}" ]]; then
        kill "${timer_pid}" 2>/dev/null || true
    fi
    if [[ -n "${active_child_pid:-}" ]]; then
        kill "${active_child_pid}" 2>/dev/null || true
    fi
    if [[ -n "${worker_pid:-}" ]]; then
        kill "${worker_pid}" 2>/dev/null || true
    fi
    if [[ -n "${dask_pid:-}" ]]; then
        kill "${dask_pid}" 2>/dev/null || true
    fi
    rm -f "${scheduler_file}"
}
trap on_usr1 USR1
trap cleanup EXIT
start_walltime_timer

if [[ "${PREPARE_HOURLY}" == "1" ]]; then
    set +e
    prepare_hourly_cache "${experiment_key}"
    prepare_status=$?
    set -e
    if [[ "${prepare_status}" == "99" ]]; then
        echo "Hourly cache preparation paused for continuation."
        exit 0
    elif [[ "${prepare_status}" != "0" ]]; then
        exit "${prepare_status}"
    fi
fi
if [[ "${PREPARE_ONLY}" == "1" ]]; then
    if hourly_cache_complete "${experiment_key}"; then
        if [[ "${AUTO_TRACK_AFTER_PREPARE}" == "1" ]]; then
            submit_followup idfeature "hourly cache complete"
        fi
        echo "PREPARE_ONLY=1, hourly cache preparation complete. Exiting before Dask tracking."
    else
        submit_followup prepare "hourly cache incomplete"
        echo "PREPARE_ONLY=1, hourly cache still incomplete. Exiting after submitting continuation."
    fi
    exit 0
fi

if ! hourly_cache_complete "${experiment_key}"; then
    submit_followup prepare "hourly cache missing before tracking"
    echo "Hourly cache is incomplete; submitted a preparation continuation instead of starting tracking."
    exit 0
fi

if [[ "${current_stage}" != "idfeature" && "${current_stage}" != "downstream" ]]; then
    current_stage="idfeature"
fi
echo "Starting Dask scheduler..."
"${DASK_BIN}" scheduler \
    --interface "${DASK_INTERFACE}" \
    --scheduler-file "${scheduler_file}" &
dask_pid=$!

until [[ -f "${scheduler_file}" ]]; do
    if ! kill -0 "${dask_pid}" 2>/dev/null; then
        echo "Dask scheduler exited before writing ${scheduler_file}" >&2
        exit 1
    fi
    sleep 5
done

echo "Starting Dask workers..."
srun --ntasks="${ntasks}" --ntasks-per-node="${SLURM_NTASKS_PER_NODE}" \
     "${DASK_BIN}" worker \
     --scheduler-file "${scheduler_file}" \
     --interface "${DASK_INTERFACE}" \
     --nthreads 1 \
     --memory-limit "${DASK_WORKER_MEMORY_LIMIT}" &
worker_pid=$!

sleep 10

echo "Running PyFLEXTRKR ${current_stage} stage..."
workflow_args=(
    "${PYTHON_BIN}" "${RUN_SCRIPT}" "${CONFIG_FILE}" "${scheduler_file}"
    --experiment-key "${experiment_key}"
    --stage "${current_stage}"
)
if [[ -n "${STARTDATE}" ]]; then
    workflow_args+=(--startdate "${STARTDATE}")
fi
if [[ -n "${ENDDATE}" ]]; then
    workflow_args+=(--enddate "${ENDDATE}")
fi
set +e
run_interruptible "PyFLEXTRKR ${current_stage} stage" "${workflow_args[@]}"
workflow_status=$?
set -e
if [[ "${workflow_status}" != "0" ]]; then
    if [[ "${resubmit_requested}" == "1" ]]; then
        echo "Tracking interrupted for continuation; next tracking job will resume."
        exit 0
    fi
    exit "${workflow_status}"
fi

if [[ "${resubmit_requested}" == "1" ]]; then
    echo "Tracking stage completed while a continuation was already requested."
    exit 0
fi

if [[ "${current_stage}" == "idfeature" ]]; then
    submit_followup downstream "cloud identification complete"
    echo "Cloud identification complete; submitted downstream tracking stage."
    exit 0
fi

date
