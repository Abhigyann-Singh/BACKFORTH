#!/bin/bash

# --- Function for Walker2d (GPUs 3 & 4) ---
run_walker() {
    dataset_types=("random" "expert" "medium" "medium-expert")
    seeds=(0 1 2 3 4)
    gpu_pool=(3 4)
    env_name="walker2d"
    idx=0
    for dtype in "${dataset_types[@]}"; do
        for seed in "${seeds[@]}"; do
            current_gpu=${gpu_pool[$idx]}
            full_env="${env_name}-${dtype}-v2"
            echo "[GPU $current_gpu] Starting Walker-$dtype Seed $seed"
            CUDA_VISIBLE_DEVICES=$current_gpu python train_ensemble_forward.py \
                --env "$full_env" \
                --seed "$seed" \
                --project "ForwardModels" \
                --group "Ensemble-$env_name-$dtype" \
                --name "Ens-$env_name-$dtype-s$seed" \
                --device "cuda" &
            
            idx=$(( (idx + 1) % 2 ))
            if [ $idx -eq 0 ]; then wait; fi # Wait so we only run 2 at a time
        done
    done
}

# Launch both background loops
run_walker &

wait
echo "--- All 40 runs complete across 4 GPUs! ---"