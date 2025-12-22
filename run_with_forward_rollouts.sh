#!/bin/bash

# Example script to train IQL with forward rollouts
# First train the ensemble models, then use them for forward rollouts

base_envs=("hopper" "walker2d")
dataset_types=("random" "expert")
seeds=(0 1 2 3 4)
project_name="backforth"

for env_base_name in "${base_envs[@]}"; do
    for dataset_type in "${dataset_types[@]}"; do
        env_name="${env_base_name}-${dataset_type}-v2"
        group_name="IQL-${env_base_name}-${dataset_type}"
        
        for seed in "${seeds[@]}"; do
            run_name="${group_name}-seed${seed}"
            
            echo "--- Starting training for ${env_name} with seed ${seed} ---"
            echo "--- Group: ${group_name} ---"
            
            # Step 1: Train ensemble models for forward rollouts
            echo "Training ensemble models..."
            python iql_forward/train_ensemble_forward.py \
                --env $ENV_NAME \
                --epochs 50 \
                --batch_size 1024 \
                --lr 3e-4 \
                

            # Step 2: Train IQL with forward rollouts
            echo "Training IQL with forward rollouts..."
            python iql_forward/iql_forward.py \
                --config-name iql_forward \
                --env $ENV_NAME \
                --seed $SEED \
                --use_forward_rollouts True \
                --rollout_start_iter 50000 \
                --rollout_end_iter 500000 \
                --epsilon 0.1 \
                --rollout_batch_size 256 \
                --rollout_buffer_size 100000 \
                --ensemble_path "iql_forward/models" \
                --max_timesteps 1000000 \
                --eval_freq 5000
            
            echo "--- Finished training for ${env_name} with seed ${seed} ---\n"
        done
    done
done

echo "Training complete!"