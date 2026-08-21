#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HEALPIX_SCRIPT="${HEALPIX_SCRIPT:-${SCRIPT_DIR}/healpix.sh}"
DEPENDENCY="${1:-${DEPENDENCY:-}}"
CHAIN_RESUBMIT_VALUE="${CHAIN_RESUBMIT:-1}"
AUTO_TRACK_VALUE="${AUTO_TRACK_AFTER_PREPARE:-1}"

if [[ "${DEPENDENCY}" == "-h" || "${DEPENDENCY}" == "--help" ]]; then
    cat <<'USAGE'
Usage:
  ./submit_healpix_chain.sh
  ./submit_healpix_chain.sh <jobid-or-dependency>

Examples:
  # Start a new full 0-2 array chain.
  ./submit_healpix_chain.sh

  # Submit a continuation after the currently running array job finishes or hits walltime.
  ./submit_healpix_chain.sh 25656891

  # Submit only one array member.
  ARRAY=0 ./submit_healpix_chain.sh

Environment overrides are passed through by sbatch --export=ALL, e.g. YEARS=1984-1993.
Set AUTO_TRACK_AFTER_PREPARE=0 to stop after the hourly cache is complete.
USAGE
    exit 0
fi

if [[ ! -x "${HEALPIX_SCRIPT}" ]]; then
    echo "Missing or non-executable HEALPix Slurm script: ${HEALPIX_SCRIPT}" >&2
    exit 1
fi

sbatch_args=(
    --export=ALL,CHAIN_STAGE=prepare,PREPARE_HOURLY=1,PREPARE_ONLY=1,CHAIN_RESUBMIT=${CHAIN_RESUBMIT_VALUE},AUTO_TRACK_AFTER_PREPARE=${AUTO_TRACK_VALUE}
)

if [[ -n "${ARRAY:-}" ]]; then
    sbatch_args+=(--array="${ARRAY}")
fi

if [[ -n "${DEPENDENCY}" ]]; then
    if [[ "${DEPENDENCY}" == after*:* ]]; then
        sbatch_args+=(--dependency="${DEPENDENCY}")
    else
        sbatch_args+=(--dependency="afterany:${DEPENDENCY}")
    fi
fi

echo "Submitting chained HEALPix workflow:"
echo "  script     : ${HEALPIX_SCRIPT}"
echo "  array      : ${ARRAY:-from script}"
echo "  dependency : ${DEPENDENCY:-none}"
echo "  auto track : ${AUTO_TRACK_VALUE}"
sbatch "${sbatch_args[@]}" "${HEALPIX_SCRIPT}"
