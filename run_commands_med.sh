#!/bin/bash
# This script runs IQL training for a set of environments and seeds.

base_envs=("walker2d")
dataset_types=("random" "expert" "medium" "medium-expert")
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
            
            python iql.py \
                --project "${project_name}" \
                --group "${group_name}" \
                --name "${run_name}" \
                --env "${env_name}" \
                --seed "${seed}" \
            
            echo "--- Finished training for ${env_name} with seed ${seed} ---\n"
        done
    done
done
