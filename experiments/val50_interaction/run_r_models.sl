#!/bin/bash -e
#SBATCH --job-name=sicg_val50_r
#SBATCH --partition=milan
#SBATCH --cpus-per-task=5
#SBATCH --mem=12G
#SBATCH --time=16:00:00
#SBATCH --array=1-160
#SBATCH --output=sicg_val50_r_%A_%a.out

module purge
module load R/4.3.2-foss-2023a

export R_LIBS_USER="/nesi/nobackup/uoa04264/R_libs_4.3.2:${R_LIBS_USER:+${R_LIBS_USER}:}${HOME}/R/x86_64-pc-linux-gnu-library/4.3"
# Each task forks 5 chains, so keep one BLAS thread per process.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    echo "Running unified retrieval & 5% vs 50% comparison..."
    Rscript run_r_models.R --mode retrieve
else
    echo "Running R array task ${SLURM_ARRAY_TASK_ID} on $(hostname) (${SLURM_CPUS_PER_TASK} CPUs)"
    Rscript run_r_models.R --mode run --task_id "$SLURM_ARRAY_TASK_ID"
fi
