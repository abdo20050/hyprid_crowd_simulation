#!/bin/bash
#SBATCH --job-name=crowd_benchmark
#SBATCH --output=/home/abdulna/ibex_crowd_sim/benchmark_%j.log
#SBATCH --error=/home/abdulna/ibex_crowd_sim/benchmark_%j.err
#SBATCH --gpus=1
#SBATCH --constraint=v100
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

# Load environment
module load cuda/12.1
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source /home/abdulna/miniconda3/etc/profile.d/conda.sh 2>/dev/null
conda activate crowd_sim

# Navigate to code dir and run benchmark
cd /home/abdulna/ibex_crowd_sim
python benchmark.py
echo "BENCHMARK_COMPLETE"
