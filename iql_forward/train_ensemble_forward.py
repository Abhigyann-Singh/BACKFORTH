# Trains ensemble models for forward rollouts:
# 1) Next-state model     : (s, a)  -> s'
# 2) Inverse-action model : (s, s') -> a
# 3) Reward model         : (s, s') -> r

import os
import random
import uuid
from dataclasses import asdict, dataclass
from typing import List

import gym
import d4rl
import numpy as np
import pyrallis
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import wandb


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

    group: str = "ForwardModels"
    project: str = "backforth"
    name: str = "forward_ensemble"


# =====================
# Utils
# =====================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def wandb_init(config: dict) -> None:
    wandb.init(
        config=config,
        project=config.get("project", "ForwardModels"),
        group=config.get("group", "EnsembleTraining"),
        name=config.get("name"),
        id=str(uuid.uuid4()),
    )
    wandb.run.save()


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

    s_raw = torch.tensor(dataset["observations"], dtype=torch.float32)
    a_raw = torch.tensor(dataset["actions"], dtype=torch.float32)
    s_next_raw = torch.tensor(dataset["next_observations"], dtype=torch.float32)
    r = torch.tensor(dataset["rewards"], dtype=torch.float32).unsqueeze(-1)

    s_mean, s_std = s_raw.mean(0), s_raw.std(0) + 1e-6
    a_mean, a_std = a_raw.mean(0), a_raw.std(0) + 1e-6
    r_mean, r_std = r.mean(0), r.std(0) + 1e-6

    stats = {
        "s_mean": s_mean,
        "s_std": s_std,
        "a_mean": a_mean,
        "a_std": a_std,
        "r_mean": r_mean,
        "r_std": r_std,
    }

    s = (s_raw - s_mean) / s_std
    a = (a_raw - a_mean) / a_std
    s_next = (s_next_raw - s_mean) / s_std
    r = (r - r_mean) / r_std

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
        stats,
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
    # criterion_none = nn.MSELoss(reduction='none')
    ensemble.train()

    for epoch in range(epochs):
        total_loss = 0.0
        model_losses = [0.0 for _ in range(len(ensemble.models))]
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            preds = ensemble(x)

            # masks = torch.bernoulli(torch.ones(len(ensemble.models), x.shape[0]) * 0.8).to(device)

            losses = []

            for i, pred in enumerate(preds):
                loss = criterion(pred, y)
                # loss_all = criterion_none(pred, y).mean(dim=1)
                optimizers[i].zero_grad()
                loss.backward()
                optimizers[i].step()
                losses.append(loss.item())
                model_losses[i] += loss.item()
                # model_losses[i] += (loss_all * masks[i]).sum().item() / masks[i].sum().item()

            total_loss += sum(losses) / len(losses)


        # Log metrics to wandb (IQL Style)
        avg_loss = total_loss / len(dataloader)
        log_dict = {f"{name}/avg_loss": avg_loss}
        for i, m_loss in enumerate(model_losses):
            log_dict[f"{name}/model_{i}_loss"] = m_loss / len(dataloader)
        
        wandb.log(log_dict, step=epoch)
        print(f"[{name}] Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.6f}")


# =====================
# Main
# =====================
@pyrallis.wrap()
def train(config: ModelTrainConfig):
    base_save_path = os.path.join(config.save_dir, config.env)
    os.makedirs(base_save_path, exist_ok=True)

    wandb_init(asdict(config))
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
        stats,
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

    stats_path = os.path.join(base_save_path, "stats.pth")
    torch.save(stats, stats_path)
    wandb.save(stats_path, base_path=config.save_dir)
    print(f"Saved normalizing stats to {stats_path}")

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
        wandb.save(f'{next_state_dir}/model_{i}.pth', base_path=config.save_dir)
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
        wandb.save(f'{inverse_dynamic_dir}/model_{i}.pth', base_path=config.save_dir)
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
        wandb.save(f'{reward_dir}/model_{i}.pth', base_path=config.save_dir)
    print(f"Saved Reward models to {reward_dir}")


if __name__ == "__main__":
    train()
