#!/bin/bash -e
#SBATCH --job-name=sicg_abl_pack_s
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --array=1-250
#SBATCH --time=02:00:00
#SBATCH --partition=milan

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"

echo "Job Started. Array Task ID: $SLURM_ARRAY_TASK_ID"

PROFILES=("pack_single")

for CURRENT_TASK in "${PROFILES[@]}"; do
    echo "Running Python simulation for: $CURRENT_TASK"
    python run_ablation.py --profile $CURRENT_TASK --enable_slurm_array
done
