#!/bin/bash
#SBATCH --job-name=au_post
#SBATCH --account=yoojk20-ic
#SBATCH --partition=IllinoisComputes
#SBATCH --time=72:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --export=NONE

module purge
module load matlab/24.1
module load miniconda3/24.9.2

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mnpbem

echo "Job started on $(date)"

echo "---------- Start simulation: Au dimer 0.0 nm gap ----------"
cd /u/yoojk20/workspace/mnpbem_simulation
python run_postprocess.py --str-conf ./config/dimer/au/str/r0.2/config_str_au_r0.2_g0.0.py --sim-conf ./config/dimer/au/sim/r0.2/config_sim_au_r0.2_g0.0.py --verbose

echo "---------- Start simulation: Au dimer 0.2 nm gap ----------"
cd /u/yoojk20/workspace/mnpbem_simulation
python run_postprocess.py --str-conf ./config/dimer/au/str/r0.2/config_str_au_r0.2_g0.2.py --sim-conf ./config/dimer/au/sim/r0.2/config_sim_au_r0.2_g0.2.py --verbose

echo "---------- Start simulation: Au dimer 0.4 nm gap ----------"
cd /u/yoojk20/workspace/mnpbem_simulation
python run_postprocess.py --str-conf ./config/dimer/au/str/r0.2/config_str_au_r0.2_g0.4.py --sim-conf ./config/dimer/au/sim/r0.2/config_sim_au_r0.2_g0.4.py --verbose

echo "---------- Start simulation: Au dimer 0.6 nm gap ----------"
cd /u/yoojk20/workspace/mnpbem_simulation
python run_postprocess.py --str-conf ./config/dimer/au/str/r0.2/config_str_au_r0.2_g0.6.py --sim-conf ./config/dimer/au/sim/r0.2/config_sim_au_r0.2_g0.6.py --verbose

echo "---------- Start simulation: Au dimer 0.8 nm gap ----------"
cd /u/yoojk20/workspace/mnpbem_simulation
python run_postprocess.py --str-conf ./config/dimer/au/str/r0.2/config_str_au_r0.2_g0.8.py --sim-conf ./config/dimer/au/sim/r0.2/config_sim_au_r0.2_g0.8.py --verbose

echo "---------- Start simulation: Au dimer 1.0 nm gap ----------"
cd /u/yoojk20/workspace/mnpbem_simulation
python run_postprocess.py --str-conf ./config/dimer/au/str/r0.2/config_str_au_r0.2_g1.0.py --sim-conf ./config/dimer/au/sim/r0.2/config_sim_au_r0.2_g1.0.py --verbose

echo "---------- Start simulation: Au dimer 3.0 nm gap ----------"
cd /u/yoojk20/workspace/mnpbem_simulation
python run_postprocess.py --str-conf ./config/dimer/au/str/r0.2/config_str_au_r0.2_g3.0.py --sim-conf ./config/dimer/au/sim/r0.2/config_sim_au_r0.2_g3.0.py --verbose

echo "---------- Start simulation: Au dimer 5.0 nm gap ----------"
cd /u/yoojk20/workspace/mnpbem_simulation
python run_postprocess.py --str-conf ./config/dimer/au/str/r0.2/config_str_au_r0.2_g5.0.py --sim-conf ./config/dimer/au/sim/r0.2/config_sim_au_r0.2_g5.0.py --verbose

