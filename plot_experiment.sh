#!/bin/bash

# 使用方法: ./plot_experiment.sh [penalty_coef] [rollout_length]
# 例如: ./plot_experiment.sh 18 5

PENALTY_COEF=${1:-18}  # 默认值18
ROLLOUT_LENGTH=${2:-5}  # 默认值5

echo "绘制 penalty_coef=${PENALTY_COEF}, rollout_length=${ROLLOUT_LENGTH} 的结果..."

python utils/plotter.py \
   --root-dir log \
   --task halfcheetah-medium-v2 \
   --algos "mobile&penalty_coef=${PENALTY_COEF}&rollout_length=${ROLLOUT_LENGTH}" \
   --query-file policy_training_progress.csv \
   --query-x timestep \
   --query-y eval/normalized_episode_reward \
   --title "Halfcheetah Medium (penalty_coef=${PENALTY_COEF})" \
   --xlabel "Training Steps" \
   --ylabel "Normalized Episode Reward" \
   --output-path halfcheetah_penalty${PENALTY_COEF}_rollout${ROLLOUT_LENGTH}.png

echo "图表已生成：halfcheetah_penalty${PENALTY_COEF}_rollout${ROLLOUT_LENGTH}.png"