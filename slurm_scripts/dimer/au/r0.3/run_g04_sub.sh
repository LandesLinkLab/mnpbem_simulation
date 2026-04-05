#!/bin/bash
#SBATCH --job-name=au04_s
#SBATCH --account=yoojk20-ic
#SBATCH --partition=IllinoisComputes
#SBATCH --time=72:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --export=NONE

module purge
module load matlab/24.1
module load miniconda3/24.9.2

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mnpbem
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

echo "Job started on $(date)"

echo "---------- Start simulation: Au dimer 0.4 nm gap ----------"
cd /u/yoojk20/workspace/mnpbem_simulation
./master.sh --str-conf ./config/dimer/au/str/r0.3/config_str_au_r0.3_g0.4_sub.py --sim-conf ./config/dimer/au/sim/r0.3/config_sim_au_r0.3_g0.4_sub.py --verbose

echo "Job finished on $(date)"

