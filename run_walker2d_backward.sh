#!/bin/bash
set -e  

export CUDA_VISIBLE_DEVICES=4

echo "Using GPU: $CUDA_VISIBLE_DEVICES"

ENV_NAME="walker2d-medium-expert-v2"
EPOCHS=75
ENSEMBLE_PATH="iql_backward/models"

echo "----------------------------------------------------------------"
echo "Step 1: Training ensemble for $ENV_NAME over $EPOCHS epochs"
echo "----------------------------------------------------------------"

python iql_backward/train_ensemble_backward.py \
    --env_name $ENV_NAME \
    --num_epochs $EPOCHS

echo "----------------------------------------------------------------"
echo "Step 2: Training IQL with backward rollouts using trained ensemble"
echo "----------------------------------------------------------------"

python iql_backward/iql_backward.py \
    --env $ENV_NAME \
    --use_backward_rollouts True \
    --ensemble_path $ENSEMBLE_PATH \
    --device "cuda"

echo "Done."
