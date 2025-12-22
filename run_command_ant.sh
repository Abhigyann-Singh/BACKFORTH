#!/bin/bash
# This script runs IQL training for a set of environments and seeds.

envs=("antmaze-umaze-v0" "antmaze-umaze-diverse-v0" "antmaze-medium-play-v0" "antmaze-medium-diverse-v0")
seeds=(0 1 2 3 4)
project_name="backforth"

for env_name in "${envs[@]}"; do
    group_name="IQL-${env_name}"
    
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
