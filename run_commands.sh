#!/bin/bash

# --- Function for Hopper (GPUs 0 & 1) ---
run_hopper() {
    dataset_types=("random" "expert" "medium" "medium-expert")
    seeds=(0 1 2 3 4)
    gpu_pool=(0 1)
    idx=0
    for dtype in "${dataset_types[@]}"; do
        for seed in "${seeds[@]}"; do
            current_gpu=${gpu_pool[$idx]}
            echo "[GPU $current_gpu] Starting Hopper-$dtype Seed $seed"
            CUDA_VISIBLE_DEVICES=$current_gpu python iql.py \
                --project "backforth" --env "hopper-$dtype-v2" --seed "$seed" \
                --group "IQL-hopper-$dtype" --name "IQL-hopper-$dtype-s$seed" &
            
            idx=$(( (idx + 1) % 2 ))
            if [ $idx -eq 0 ]; then wait; fi # Wait so we only run 2 at a time
        done
    done
}

# --- Function for Walker2d (GPUs 3 & 4) ---
run_walker() {
    dataset_types=("random" "expert" "medium" "medium-expert")
    seeds=(0 1 2 3 4)
    gpu_pool=(3 4)
    idx=0
    for dtype in "${dataset_types[@]}"; do
        for seed in "${seeds[@]}"; do
            current_gpu=${gpu_pool[$idx]}
            echo "[GPU $current_gpu] Starting Walker-$dtype Seed $seed"
            CUDA_VISIBLE_DEVICES=$current_gpu python iql.py \
                --project "backforth" --env "walker2d-$dtype-v2" --seed "$seed" \
                --group "IQL-walker2d-$dtype" --name "IQL-walker2d-$dtype-s$seed" &
            
            idx=$(( (idx + 1) % 2 ))
            if [ $idx -eq 0 ]; then wait; fi # Wait so we only run 2 at a time
        done
    done
}

# Launch both background loops
run_hopper &
run_walker &

wait
echo "--- All 40 runs complete across 4 GPUs! ---"