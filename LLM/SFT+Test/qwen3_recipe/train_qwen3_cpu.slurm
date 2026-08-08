#!/bin/bash

#SBATCH --job-name=qwen3_4k_sft
#SBATCH --partition=COMPUTE2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=30-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="$HOME/projects/qwen3_recipe"
cd "$PROJECT_DIR"

mkdir -p data logs outputs

export MAMBA_ROOT_PREFIX="$HOME/micromamba_root"
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate qwen3_recipe

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

export HF_HOME="$HOME/hf_cache"
export HF_DATASETS_CACHE="$HOME/hf_cache/datasets"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory request: 60G"
echo "Start time: $(date)"
python --version

python - <<'PY'
import torch, transformers, peft, datasets, accelerate, safetensors
print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("peft:", peft.__version__)
print("datasets:", datasets.__version__)
print("accelerate:", accelerate.__version__)
print("CUDA available:", torch.cuda.is_available())
PY

python -u train.py \
  --model_name Qwen/Qwen3-0.6B \
  --train_files \
    data/cibolingua_2000_4cuisines_sft/train.jsonl \
    data/cibolingua_2000_template_Western_sft/train.jsonl \
  --output_dir outputs/qwen3_06b_cibolingua_4k_lora_len5120s_ep2 \
  --max_seq_length 5120 \
  --num_train_epochs 2 \
  --batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 8e-5 \
  --validation_split 0.05 \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  --logging_steps 5 \
  --save_steps 200 \
  --eval_steps 200 \
  --save_total_limit 3 \
  --dataloader_num_workers 8 \
  --seed 42 \
  --use_cpu

echo "End time: $(date)"
echo "Fine-tuning finished."
