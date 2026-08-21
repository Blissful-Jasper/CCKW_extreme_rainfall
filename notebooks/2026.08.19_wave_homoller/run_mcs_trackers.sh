#!/bin/bash
#SBATCH --job-name=mcs_tracks
#SBATCH --partition=compute
#SBATCH --account=mh1498
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=256G
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --mail-user=xianpu.ji@mpimet.mpg.de
#SBATCH --output=logs/mcs_tracks_%j.out
#SBATCH --error=logs/mcs_tracks_%j.err

set -e

# ============================================================
# 1. 环境
# ============================================================

# 如果你使用 conda
source ~/.bashrc
conda activate xianpu

# 防止某些数学库偷偷开很多线程
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

echo "============================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Node:         $SLURMD_NODENAME"
echo "CPUs:         $SLURM_CPUS_PER_TASK"
echo "Start time:   $(date)"
echo "============================================"


# ============================================================
# 2. 路径
# ============================================================

SCRIPT=/work/mh1498/m301257/code_extreme_event/notebooks/2026.08.19_wave_homoller/extract_mcs_tracks.py

OUT_DIR=/work/mh1498/m301257/code_extreme_event/MCS/trajectory

CNTL_MASK=/work/mh1498/m301257/code_extreme_event/data/MCSs_tracking_Moaap/combined/cntl/yearly_masks/cntl_mcs_mask_1980.nc
P4K_MASK=/work/mh1498/m301257/code_extreme_event/data/MCSs_tracking_Moaap/combined/p4k/yearly_masks/p4k_mcs_mask_1980.nc

CNTL_PR=/work/mh1498/m301257/code_extreme_event/data/mcs_input/cntl/PT20M_R02B08_hpz8_CDO
P4K_PR=/work/mh1498/m301257/code_extreme_event/data/mcs_input/p4k/PT20M_R02B08_hpz8_CDO
YEARS=(1980)
mkdir -p ${OUT_DIR}
mkdir -p logs


# ============================================================
# 3. CNTL
# ============================================================

for YEAR in "${YEARS[@]}"
do
    for MONTH in $(seq 1 12)
    do

        echo ""
        echo "============================================"
        echo "Processing CNTL ${YEAR}-${MONTH}"
        echo "Start: $(date)"
        echo "============================================"

        python -u ${SCRIPT} \
            --experiment CNTL \
            --year ${YEAR} \
            --month ${MONTH} \
            --mask-file ${CNTL_MASK} \
            --pr-root ${CNTL_PR} \
            --out-dir ${OUT_DIR}

        echo "Finished CNTL ${YEAR}-${MONTH}: $(date)"

    done
done


# ============================================================
# 4. P4K
# ============================================================

for YEAR in "${YEARS[@]}"
do
    for MONTH in $(seq 1 12)
    do

        echo ""
        echo "============================================"
        echo "Processing P4K ${YEAR}-${MONTH}"
        echo "Start: $(date)"
        echo "============================================"

        python -u ${SCRIPT} \
            --experiment P4K \
            --year ${YEAR} \
            --month ${MONTH} \
            --mask-file ${P4K_MASK} \
            --pr-root ${P4K_PR} \
            --out-dir ${OUT_DIR}

        echo "Finished P4K ${YEAR}-${MONTH}: $(date)"

    done
done


echo ""
echo "============================================"
echo "All finished"
echo "End time: $(date)"
echo "============================================"
