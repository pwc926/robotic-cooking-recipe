#!/bin/bash

#SBATCH --job-name=qwen3_4k_infer
#SBATCH --partition=COMPUTE2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=10-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="$HOME/projects/qwen3_recipe"
cd "$PROJECT_DIR"

mkdir -p logs test_results

# Activate the Micromamba environment
export MAMBA_ROOT_PREFIX="$HOME/micromamba_root"
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate qwen3_recipe

# CPU multithreading configuration
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# Avoid nested thread oversubscription
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# Hugging Face cache
export HF_HOME="$HOME/hf_cache"
export HF_DATASETS_CACHE="$HOME/hf_cache/datasets"

mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

echo "=================================================="
echo "Formal Qwen3 inference"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Partition: $SLURM_JOB_PARTITION"
echo "CPU cores: $SLURM_CPUS_PER_TASK"
echo "Start time: $(date)"
echo "=================================================="

python --version

python - <<'PY'
import torch
import transformers
import peft
import safetensors

print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("peft:", peft.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CPU threads:", torch.get_num_threads())
PY

python -u infer.py \
  --base_model Qwen/Qwen3-0.6B \
  --adapter_dir outputs/qwen3_06b_cibolingua_4k_lora_len5120s_ep2 \
  --test_file data/test.jsonl \
  --output_file test_results/qwen3_06b_cibolingua_4k_test_outputs.jsonl \
  --max_input_length 4096 \
  --max_new_tokens 3072 \
  --repetition_penalty 1.05 \
  --num_threads "$SLURM_CPUS_PER_TASK" \
  --resume \
  --merge_lora \
  --use_cpu

echo "=================================================="
echo "End time: $(date)"
echo "Inference job finished."
echo "=================================================="
