# Trains ensemble models for forward rollouts:
# 1) Next-state model     : (s, a)  -> s'
# 2) Inverse-action model : (s, s') -> a
# 3) Reward model         : (s, s') -> r

import os
import random
import uuid
from dataclasses import dataclass
from typing import List

import gym
import d4rl
import numpy as np
import pyrallis
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# =====================
# Config
# =====================
@dataclass
class ModelTrainConfig:
    env: str = "hopper-medium-v2"

    ensemble_size: int = 5
    hidden_dim: int = 512
    n_hidden: int = 3

    batch_size: int = 1024
    lr: float = 3e-4
    epochs: int = 100

    seed: int = 0
    device: str = "cuda"
    save_dir: str = "./models"


# =====================
# Utils
# =====================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =====================
# MLP
# =====================
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_hidden):
        super().__init__()
        layers = []
        dims = [input_dim] + [hidden_dim] * n_hidden + [output_dim]
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# =====================
# Ensemble
# =====================
class Ensemble(nn.Module):
    def __init__(self, models: List[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        return [m(x) for m in self.models]


# =====================
# Dataset
# =====================
def build_datasets(env_name):
    env = gym.make(env_name)
    dataset = d4rl.qlearning_dataset(env)

    s = torch.tensor(dataset["observations"], dtype=torch.float32)
    a = torch.tensor(dataset["actions"], dtype=torch.float32)
    s_next = torch.tensor(dataset["next_observations"], dtype=torch.float32)
    r = torch.tensor(dataset["rewards"], dtype=torch.float32).unsqueeze(-1)

    # Next-state: (s, a) -> s'
    fwd_inputs = torch.cat([s, a], dim=1)
    fwd_targets = s_next

    # Inverse-action: (s, s') -> a
    inv_inputs = torch.cat([s, s_next], dim=1)
    inv_targets = a

    # Reward: (s, s') -> r
    rew_inputs = torch.cat([s, s_next], dim=1)
    rew_targets = r

    state_dim = s.shape[1]
    action_dim = a.shape[1]

    return (
        TensorDataset(fwd_inputs, fwd_targets),
        TensorDataset(inv_inputs, inv_targets),
        TensorDataset(rew_inputs, rew_targets),
        state_dim,
        action_dim,
    )


# =====================
# Training
# =====================
def train_ensemble(
    ensemble: Ensemble,
    dataloader: DataLoader,
    optimizers: List[optim.Optimizer],
    device: str,
    epochs: int,
    name: str,
):
    criterion = nn.MSELoss()
    ensemble.train()

    for epoch in range(epochs):
        total_loss = 0.0
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            preds = ensemble(x)
            losses = []

            for i, pred in enumerate(preds):
                loss = criterion(pred, y)
                optimizers[i].zero_grad()
                loss.backward()
                optimizers[i].step()
                losses.append(loss.item())

            total_loss += sum(losses) / len(losses)

        print(
            f"[{name}] Epoch {epoch+1}/{epochs} | "
            f"Loss: {total_loss / len(dataloader):.6f}"
        )


# =====================
# Main
# =====================
@pyrallis.wrap()
def train(config: ModelTrainConfig):
    base_save_path = os.path.join(config.save_dir, config.env)
    os.makedirs(config.save_path, exist_ok=True)
    set_seed(config.seed)

    print("---------------------------------------")
    print("Training Forward Rollout Models")
    print(f"Env: {config.env}")
    print(f"Ensemble size: {config.ensemble_size}")
    print("---------------------------------------")

    (
        fwd_dataset,
        inv_dataset,
        rew_dataset,
        state_dim,
        action_dim,
    ) = build_datasets(config.env)

    fwd_loader = DataLoader(
        fwd_dataset, batch_size=config.batch_size, shuffle=True
    )
    inv_loader = DataLoader(
        inv_dataset, batch_size=config.batch_size, shuffle=True
    )
    rew_loader = DataLoader(
        rew_dataset, batch_size=config.batch_size, shuffle=True
    )

    # ----- Models -----
    def make_ensemble(input_dim, output_dim):
        models = [
            MLP(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dim=config.hidden_dim,
                n_hidden=config.n_hidden,
            ).to(config.device)
            for _ in range(config.ensemble_size)
        ]
        opts = [optim.Adam(m.parameters(), lr=config.lr) for m in models]
        return Ensemble(models), opts

    forward_ens, forward_opts = make_ensemble(
        state_dim + action_dim, state_dim
    )
    inverse_ens, inverse_opts = make_ensemble(
        2 * state_dim, action_dim
    )
    reward_ens, reward_opts = make_ensemble(
        2 * state_dim, 1
    )

    # ----- Train -----
    train_ensemble(
        forward_ens,
        fwd_loader,
        forward_opts,
        config.device,
        config.epochs,
        "Next-State",
    )

    next_state_dir = os.path.join(base_save_path, "next_state")
    os.makedirs(next_state_dir, exist_ok=True)
    for i, model in enumerate(forward_ens.models):
        torch.save(model.state_dict(), f'{next_state_dir}/model_{i}.pth')
    print(f"Saved Next-State models to {next_state_dir}")

    train_ensemble(
        inverse_ens,
        inv_loader,
        inverse_opts,
        config.device,
        config.epochs,
        "Inverse-Action",
    )

    inverse_dynamic_dir = os.path.join(base_save_path, "inverse_dynamic")
    os.makedirs(inverse_dynamic_dir, exist_ok=True)
    for i, model in enumerate(inverse_ens.models):
        torch.save(model.state_dict(), f'{inverse_dynamic_dir}/model_{i}.pth')
    print(f"Saved Inverse-Action models to {inverse_dynamic_dir}")

    train_ensemble(
        reward_ens,
        rew_loader,
        reward_opts,
        config.device,
        config.epochs,
        "Reward",
    )

    reward_dir = os.path.join(base_save_path, "reward")
    os.makedirs(reward_dir, exist_ok=True)
    for i, model in enumerate(reward_ens.models):
        torch.save(model.state_dict(), f'{reward_dir}/model_{i}.pth')
    print(f"Saved Reward models to {reward_dir}")


if __name__ == "__main__":
    train()
