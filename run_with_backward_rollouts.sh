#!/bin/bash

# Example script to train IQL with backward rollouts
# First train the ensemble models, then use them for backward rollouts

ENV_NAME="halfcheetah-medium-v2"
SEED=0

# Step 1: Train ensemble models for backward rollouts
echo "Training ensemble models..."
python iql_backward/train_ensemble_backward.py \
    --env_name $ENV_NAME \
    --num_epochs 50 \
    --batch_size 256 \
    --lr 1e-3

# Step 2: Train IQL with backward rollouts
echo "Training IQL with backward rollouts..."
python iql_backward/iql_backward.py \
    --config-name iql_backward \
    --env $ENV_NAME \
    --seed $SEED \
    --use_backward_rollouts True \
    --rollout_start_iter 50000 \
    --rollout_end_iter 500000 \
    --epsilon 0.1 \
    --rollout_batch_size 256 \
    --rollout_buffer_size 100000 \
    --ensemble_path "iql_backward/models" \
    --max_timesteps 1000000 \
    --eval_freq 5000

echo "Training complete!"
