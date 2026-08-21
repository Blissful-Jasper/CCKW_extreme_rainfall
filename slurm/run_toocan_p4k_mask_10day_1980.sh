#!/usr/bin/env bash
#SBATCH --account=mh1498
#SBATCH --job-name=p4k_mask_1980
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=500G
#SBATCH --time=08:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/logs/toocan_p4k_mask_10day_%j.out
#SBATCH --error=/work/mh1498/m301257/code_extreme_event/logs/toocan_p4k_mask_10day_%j.err

set -euo pipefail

project=/work/mh1498/m301257/code_extreme_event
toocan=/work/mh1498/m301257/toocan/toocan-python
python_bin=/home/m/m301257/.conda/envs/xianpu/bin/python
experiment=p4k
year=1980
segment_days=10
context_days=1
# Four concurrent writers keep metadata pressure on the shared /work
# filesystem modest.  Override explicitly only after a successful repair run.
parallel_segments="${PARALLEL_SEGMENTS:-4}"
expected_segments=37
scratch_job_root="${TMPDIR:-/tmp}/toocan-p4k-mask-${SLURM_JOB_ID}"
segment_log_dir="${scratch_job_root}/logs"
final_segment_log_dir="${project}/logs/toocan_p4k_mask_10day/${SLURM_JOB_ID}"
install_lock="${scratch_job_root}/install.lock"

if ((parallel_segments < 1 || parallel_segments > 13)); then
    echo "PARALLEL_SEGMENTS must be between 1 and 13" >&2
    exit 2
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export MPLCONFIGDIR="/tmp/mpl-toocan-mask-${SLURM_JOB_ID}"

mkdir -p "${MPLCONFIGDIR}" "${segment_log_dir}"
cd "${project}"

scratch_available_kb=$(df -Pk "${scratch_job_root}" | awk 'NR == 2 {print $4}')
if [[ -z "${scratch_available_kb}" ]] || ((scratch_available_kb < 20 * 1024 * 1024)); then
    echo "at least 20 GiB of node-local scratch space is required" >&2
    exit 1
fi

echo "job id            : ${SLURM_JOB_ID}"
echo "node              : ${SLURMD_NODENAME:-unknown}"
echo "experiment        : ${experiment}"
echo "year              : ${year}"
echo "core segment      : ${segment_days} days"
echo "context           : ${context_days} day on each available side"
echo "segments          : ${expected_segments}"
echo "parallel segments : ${parallel_segments} on one node"
echo "local segment logs: ${segment_log_dir}"
echo "saved segment logs: ${final_segment_log_dir}"
date

run_segment() {
    local index="$1"
    local label
    label=$(printf '%02d' "${index}")
    "${python_bin}" "${project}/scripts/run_toocan_mask_segment_staged.py" \
        --experiment "${experiment}" \
        --year "${year}" \
        --segment-index "${index}" \
        --segment-days "${segment_days}" \
        --context-days "${context_days}" \
        --context-floor 1980-01-01 \
        --toocan "${toocan}" \
        --scratch-root "${scratch_job_root}/segments" \
        --install-lock "${install_lock}" \
        >"${segment_log_dir}/segment_${label}.out" \
        2> >(sed '/^sh: getfattr: command not found$/d' \
            >"${segment_log_dir}/segment_${label}.err")
}

save_segment_logs() {
    if ! mkdir -p "${final_segment_log_dir}"; then
        echo "warning: could not create ${final_segment_log_dir}" >&2
        return
    fi
    for logfile in "${segment_log_dir}"/segment_*; do
        [[ -f "${logfile}" ]] || continue
        if ! cp -f "${logfile}" "${final_segment_log_dir}/"; then
            echo "warning: could not save ${logfile}" >&2
        fi
    done
}

failures=()
for ((wave_start=0; wave_start<expected_segments; wave_start+=parallel_segments)); do
    pids=()
    indices=()
    wave_end=$((wave_start + parallel_segments - 1))
    ((wave_end >= expected_segments)) && wave_end=$((expected_segments - 1))
    echo "starting segment wave ${wave_start}-${wave_end}"

    for ((index=wave_start; index<=wave_end; index++)); do
        run_segment "${index}" &
        pids+=("$!")
        indices+=("${index}")
    done

    for position in "${!pids[@]}"; do
        if ! wait "${pids[${position}]}"; then
            index="${indices[${position}]}"
            failures+=("${index}")
            echo "segment ${index} failed; see ${segment_log_dir}/segment_$(printf '%02d' "${index}").err" >&2
        fi
    done
    save_segment_logs
done

if ((${#failures[@]} > 0)); then
    echo "failed segment indices: ${failures[*]}" >&2
    echo "completed segment checkpoints are preserved; rerun this job to fill only missing segments." >&2
    exit 1
fi

echo "all segments completed; collecting non-overlapping core masks"
"${python_bin}" "${project}/scripts/collect_toocan_mask_segments.py" \
    --experiment "${experiment}" \
    --year "${year}" \
    --expected-segments "${expected_segments}"

date
echo "P4K ${year} mask-only workflow completed successfully"
