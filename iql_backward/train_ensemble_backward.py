import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gym
import d4rl
import os
import argparse
from torch.utils.data import TensorDataset, DataLoader

# Define the neural network
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, n_hidden=2):
        super(MLP, self).__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(n_hidden - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def train_ensemble(data_loader, input_dim, output_dim, model_type, env_name, num_epochs=100, lr=1e-3):
    ensemble = [MLP(input_dim, output_dim) for _ in range(5)]
    optimizers = [optim.Adam(model.parameters(), lr=lr) for model in ensemble]
    loss_fn = nn.MSELoss()

    for epoch in range(num_epochs):
        for batch_idx, (inputs, targets) in enumerate(data_loader):
            for i in range(5):
                model = ensemble[i]
                optimizer = optimizers[i]

                model.train()
                optimizer.zero_grad()

                predictions = model(inputs)
                loss = loss_fn(predictions, targets)

                loss.backward()
                optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Model Type: {model_type}, Loss: {loss.item():.4f}')

    # Save models
    save_dir = f'iql_backward/models/{env_name}/{model_type}'
    os.makedirs(save_dir, exist_ok=True)
    for i, model in enumerate(ensemble):
        torch.save(model.state_dict(), f'{save_dir}/model_{i}.pth')
    print(f'Saved {model_type} models to {save_dir}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_name', type=str, default='halfcheetah-medium-v2')
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()

    # Load dataset
    env = gym.make(args.env_name)
    dataset = d4rl.qlearning_dataset(env)

    observations = torch.from_numpy(dataset['observations']).float()
    actions = torch.from_numpy(dataset['actions']).float()
    next_observations = torch.from_numpy(dataset['next_observations']).float()
    rewards = torch.from_numpy(dataset['rewards']).float().unsqueeze(1)

    state_dim = observations.shape[1]
    action_dim = actions.shape[1]

    # --- Train Previous State Model ---
    # Input: (s', a), Output: s
    prev_state_inputs = torch.cat([next_observations, actions], dim=1)
    prev_state_targets = observations
    prev_state_dataset = TensorDataset(prev_state_inputs, prev_state_targets)
    prev_state_loader = DataLoader(prev_state_dataset, batch_size=args.batch_size, shuffle=True)

    print("Training previous state models...")
    train_ensemble(
        data_loader=prev_state_loader,
        input_dim=state_dim + action_dim,
        output_dim=state_dim,
        model_type='previous_state',
        env_name=args.env_name,
        num_epochs=args.num_epochs,
        lr=args.lr
    )

    # --- Train Reward Model ---
    # Input: (s, s'), Output: r
    reward_inputs = torch.cat([observations, next_observations], dim=1)
    reward_targets = rewards
    reward_dataset = TensorDataset(reward_inputs, reward_targets)
    reward_loader = DataLoader(reward_dataset, batch_size=args.batch_size, shuffle=True)

    print("\nTraining reward models...")
    train_ensemble(
        data_loader=reward_loader,
        input_dim=state_dim * 2,
        output_dim=1,
        model_type='reward',
        env_name=args.env_name,
        num_epochs=args.num_epochs,
        lr=args.lr
    )

if __name__ == '__main__':
    main()


