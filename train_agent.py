"""
Training script for the SingleGNNAgent policy with PPO (proximal policy optimization).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import deque
import json
import os
import argparse

from BAPEnvironment import BAPEnvironment, generador
from BAPInstance import BAPInstance
from agent import SingleGNNAgent


class PPOTrainer:
    """
    Trainer for SingleGNNAgent using PPO (Proximal Policy Optimization) algorithm.

    Each update step corresponds to one single instance:
      1. Pull the current batch of training instances from generador().
         A batch is a fixed set of instances; the same batch is reused for
         `visits_per_set` consecutive updates before a new one is generated
         (with strictly increasing seeds so batches are never repeated).
      2. For each instance in the batch: collect a full rollout, compute GAE,
         and immediately run a PPO update — one update per instance.
      3. After every update, evaluate on the fixed validation set and track
         best model by the moving average (window=100) of validation rewards.
         When the batch is exhausted, fetch the next one from the generator.
    """
    def __init__(self, agent: SingleGNNAgent, learning_rate: float = 3e-4,
                 gamma: float = 0.99, gae_lambda: float = 0.95,
                 device: str = 'cpu',
                 ppo_epochs: int = 4, clip_epsilon: float = 0.2,
                 value_coef: float = 0.5, entropy_coef: float = 0.01,
                 max_grad_norm: float = 0.5, moving_avg_window: int = 100,
                 visits_per_set: int = 2):
        self.agent = agent
        self.device = torch.device(device)
        self.agent.to(self.device)

        # PPO hyperparameters
        self.ppo_epochs = ppo_epochs
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.visits_per_set = visits_per_set
        self.moving_avg_window = moving_avg_window

        # Value network (critic)
        self.value_network = nn.Sequential(
            nn.Linear(agent.hidden_dim, agent.hidden_dim),
            nn.ELU(),
            nn.Linear(agent.hidden_dim, agent.hidden_dim // 2),
            nn.ELU(),
            nn.Linear(agent.hidden_dim // 2, 1)
        ).to(self.device)

        # Optimizer for actor + critic
        self.optimizer = optim.Adam(
            list(agent.parameters()) + list(self.value_network.parameters()),
            lr=learning_rate
        )

        # Tracking
        self.episode_rewards = []          # training rewards (per update = mean over instances)
        self.validation_rewards = []       # validation rewards (per update = mean over val set)
        self.policy_losses = []
        self.value_losses = []
        self.entropy_losses = []

        self.best_val_reward = float('-inf')        # best mean reward over validation set
        self.best_train_moving_avg = float('-inf')  # best MA over last N training episodes
        self.best_model_path = None

    # ------------------------------------------------------------------
    # Rollout collection (one instance)
    # ------------------------------------------------------------------
    def _collect_rollout(self, env: BAPEnvironment, instance: BAPInstance):
        """
        Collect a full episode trajectory for a single instance.

        Returns a dict with per-step lists needed for GAE and PPO.
        """
        states_graph = []
        actions = []
        log_probs_old = []
        rewards = []
        values = []
        masks = []
        num_vessels_list = []

        state = env.reset(instance=instance)
        done = False

        while not done:
            if len(state['node_features_vessels']) == 0:
                break

            graph_data = self.agent._dict_to_data(state)
            graph_data = self.agent._move_data_to_device(graph_data, self.device)

            num_vessels = len(state['node_features_vessels'])

            edge_logits, skip_logit, info = self.agent.forward(graph_data, num_vessels)

            # Value estimate from graph embedding
            graph_emb = info['graph_emb']
            state_value = self.value_network(graph_emb.squeeze(0))

            # Build valid-edge distribution (only valid = [1,0,0] edges)
            num_edges     = edge_logits.shape[0]
            IDX_VALID     = self.agent.IDX_VALID
            valid_mask    = (graph_data.edge_attr[:num_edges, IDX_VALID] > 0.5)
            valid_indices = valid_mask.nonzero(as_tuple=True)[0]
            valid_logits  = edge_logits[valid_indices]

            combined_scores = torch.cat([valid_logits, skip_logit])
            mask = self.agent.build_action_mask(
                graph_data, edge_logits, env, device=self.device
            )
            num_possible_actions = int(mask.sum().item())

            combined_scores = combined_scores.masked_fill(~mask, float('-inf'))
            probs = torch.softmax(combined_scores, dim=0)

            dist = Categorical(probs)
            action_idx = dist.sample()
            log_prob = dist.log_prob(action_idx)

            if action_idx.item() == len(valid_logits):
                action = (-1, 0)
            else:
                orig_edge_idx = valid_indices[action_idx].item()
                vessel_idx = graph_data.edge_index[0, orig_edge_idx].item()
                berth_id   = graph_data.edge_index[1, orig_edge_idx].item()
                action = (vessel_idx, berth_id)

            next_state, reward, done, _ = env.step(action, num_edges=num_possible_actions)

            states_graph.append(state)
            actions.append(action_idx.item())
            log_probs_old.append(log_prob.item())
            rewards.append(reward)
            values.append(state_value.item())
            masks.append(mask.cpu().clone())
            num_vessels_list.append(num_vessels)

            state = next_state

        return {
            'states_graph':    states_graph,
            'actions':         actions,
            'log_probs_old':   log_probs_old,
            'rewards':         rewards,
            'values':          values,
            'masks':           masks,
            'num_vessels_list': num_vessels_list,
            'total_reward':    sum(rewards),
        }

    # ------------------------------------------------------------------
    # GAE / returns (per-instance)
    # ------------------------------------------------------------------
    def _compute_gae(self, rewards, values):
        """
        Compute Generalized Advantage Estimation (GAE) for a single instance rollout.
        The last step has no next value (terminal state → next_value = 0).

        Returns:
            returns_tensor   (T,)
            advantages_tensor (T,) — normalized
        """
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        next_value = 0.0  # terminal

        for t in reversed(range(T)):
            delta = rewards[t] + self.gamma * next_value - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            advantages[t] = last_gae
            next_value = values[t]

        returns = advantages + np.array(values, dtype=np.float32)
        advantages_tensor = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        returns_tensor = torch.tensor(returns, dtype=torch.float32, device=self.device)

        # Normalize advantages within this instance
        if T > 1:
            advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (
                advantages_tensor.std() + 1e-8
            )

        return returns_tensor, advantages_tensor

    # ------------------------------------------------------------------
    # PPO update (across aggregated batch of instances)
    # ------------------------------------------------------------------
    def _ppo_update(self, batch):
        """
        Run PPO epochs over the aggregated batch.
        `batch` is a list of per-instance trajectory dicts, each already having
        'returns' and 'advantages' tensors attached.
        """
        epoch_policy_losses = []
        epoch_value_losses = []
        epoch_entropy_losses = []

        for _ in range(self.ppo_epochs):
            policy_losses = []
            value_losses = []
            entropies = []

            for traj in batch:
                states_graph    = traj['states_graph']
                actions_list    = traj['actions']
                log_probs_old   = traj['log_probs_old']
                returns         = traj['returns']
                advantages      = traj['advantages']
                masks           = traj['masks']
                num_vessels_list = traj['num_vessels_list']

                log_probs_old_t = torch.tensor(
                    log_probs_old, dtype=torch.float32, device=self.device
                )

                for i in range(len(states_graph)):
                    graph = states_graph[i]
                    graph_data = self.agent._dict_to_data(graph)
                    graph_data = self.agent._move_data_to_device(graph_data, self.device)

                    num_vessels = num_vessels_list[i]

                    edge_logits, skip_logit, info = self.agent.forward(graph_data, num_vessels)

                    graph_emb = info['graph_emb']
                    state_value = self.value_network(graph_emb.squeeze(0))

                    # Rebuild valid-edge distribution
                    num_edges     = edge_logits.shape[0]
                    IDX_VALID     = self.agent.IDX_VALID
                    valid_mask    = (graph_data.edge_attr[:num_edges, IDX_VALID] > 0.5)
                    valid_indices = valid_mask.nonzero(as_tuple=True)[0]
                    valid_logits  = edge_logits[valid_indices]

                    combined_scores = torch.cat([valid_logits, skip_logit])
                    mask = masks[i].to(self.device)
                    combined_scores = combined_scores.masked_fill(~mask, float('-inf'))
                    probs = torch.softmax(combined_scores, dim=0)

                    dist = Categorical(probs)
                    action_idx = actions_list[i]
                    log_prob_new = dist.log_prob(
                        torch.tensor(action_idx, device=self.device)
                    )
                    entropy = dist.entropy()

                    ratio = torch.exp(log_prob_new - log_probs_old_t[i])
                    surr1 = ratio * advantages[i]
                    surr2 = torch.clamp(
                        ratio,
                        1.0 - self.clip_epsilon,
                        1.0 + self.clip_epsilon
                    ) * advantages[i]
                    policy_loss = -torch.min(surr1, surr2)
                    value_loss = F.mse_loss(state_value.squeeze(), returns[i])

                    policy_losses.append(policy_loss)
                    value_losses.append(value_loss)
                    entropies.append(entropy)

            if not policy_losses:
                continue

            policy_loss = torch.stack(policy_losses).mean()
            value_loss  = torch.stack(value_losses).mean()
            entropy_loss = torch.stack(entropies).mean()

            total_loss = (
                policy_loss
                + self.value_coef * value_loss
                - self.entropy_coef * entropy_loss
            )

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.agent.parameters()) + list(self.value_network.parameters()),
                self.max_grad_norm
            )
            self.optimizer.step()

            epoch_policy_losses.append(policy_loss.item())
            epoch_value_losses.append(value_loss.item())
            epoch_entropy_losses.append(entropy_loss.item())

        self.policy_losses.append(np.mean(epoch_policy_losses) if epoch_policy_losses else 0.0)
        self.value_losses.append(np.mean(epoch_value_losses) if epoch_value_losses else 0.0)
        self.entropy_losses.append(np.mean(epoch_entropy_losses) if epoch_entropy_losses else 0.0)

    # ------------------------------------------------------------------
    # Validation evaluation
    # ------------------------------------------------------------------
    def evaluate_on_validation(self, validation_instances, env: BAPEnvironment):
        """
        Evaluate current policy (greedy) on all validation instances.
        Returns mean total reward over the validation set.
        """
        self.agent.eval()
        self.value_network.eval()
        total_rewards = []

        with torch.no_grad():
            for instance in validation_instances:
                state = env.reset(instance=instance)
                done = False
                episode_reward = 0.0

                while not done:
                    if len(state['node_features_vessels']) == 0:
                        break

                    graph_data = self.agent._dict_to_data(state)
                    graph_data = self.agent._move_data_to_device(graph_data, self.device)

                    num_vessels = len(state['node_features_vessels'])
                    edge_logits, skip_logit, info = self.agent.forward(graph_data, num_vessels)

                    # Build valid-edge distribution
                    num_edges     = edge_logits.shape[0]
                    IDX_VALID     = self.agent.IDX_VALID
                    valid_mask    = (graph_data.edge_attr[:num_edges, IDX_VALID] > 0.5)
                    valid_indices = valid_mask.nonzero(as_tuple=True)[0]
                    valid_logits  = edge_logits[valid_indices]

                    combined_scores = torch.cat([valid_logits, skip_logit])
                    mask = self.agent.build_action_mask(
                        graph_data, edge_logits, env, device=self.device
                    )

                    combined_scores = combined_scores.masked_fill(~mask, float('-inf'))
                    probs = torch.softmax(combined_scores, dim=0)

                    action_idx = probs.argmax().item()

                    if action_idx == len(valid_logits):
                        action = (-1, 0)
                    else:
                        orig_edge_idx = valid_indices[action_idx].item()
                        v_idx = graph_data.edge_index[0, orig_edge_idx].item()
                        b_id  = graph_data.edge_index[1, orig_edge_idx].item()
                        action = (v_idx, b_id)

                    state, reward, done, _ = env.step(action)
                    episode_reward += reward

                total_rewards.append(episode_reward)

        self.agent.train()
        self.value_network.train()
        return float(np.mean(total_rewards)) if total_rewards else 0.0

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------
    def train(self, env: BAPEnvironment, num_updates: int = 100000,
              save_every: int = None, save_best: bool = True,
              checkpoint_dir: str = "checkpoints",
              validation_instances=None,
              batch_update: bool = False,
              validate_every: int = 1,
              use_tqdm: bool = True):
        """
        Train the agent.

        Each *update* consists of:
          1. Pull the current batch of instances from generador() (a full set).
             The same batch is reused for `visits_per_set` consecutive updates,
             then a new batch with fresh seeds is generated.
          2a. batch_update=False (default): for each instance, collect one rollout,
              compute GAE and immediately run a PPO update — one update per instance.
          2b. batch_update=True: collect rollouts for all instances in the batch,
              then run a single PPO update over all of them — one update per batch.
          3. After every PPO update, evaluate on the fixed validation set and track
             best model by MA-{moving_avg_window}.

        Args:
            env: BAPEnvironment instance (used only to call reset(instance=...))
            num_updates: Total number of PPO update steps
                         (instance-mode: each step = 1 instance;
                          batch-mode:    each step = 1 full batch)
            save_every: Save checkpoint every N updates (None to disable)
            save_best: Save best model based on validation moving average
            checkpoint_dir: Directory to save checkpoints
            validation_instances: List of BAPInstance for validation
            validate_every: Evaluate on the validation set every N updates (default: 1).
                            Set to a larger value (e.g. save_every) to reduce overhead.
        """
        if save_every or save_best:
            os.makedirs(checkpoint_dir, exist_ok=True)

        recent_train_rewards = deque(maxlen=self.moving_avg_window)

        # The trainer owns the batch generator
        batch_gen = generador(visits_per_set=self.visits_per_set)

        pbar = tqdm(range(num_updates), desc="Training") if use_tqdm else range(num_updates)
        update = 0
        current_batch = next(batch_gen)
        batch_idx = 0
        val_reward = 0.0
        pending_trajs = []
        pending_rewards = []
        # Shuffled view of the current batch — rebuilt each time we start a new pass
        shuffled_batch = list(current_batch)
        np.random.shuffle(shuffled_batch)

        while update < num_updates:
            instance = shuffled_batch[batch_idx]

            # ---- collect rollout and compute GAE for this instance ----
            traj = self._collect_rollout(env, instance)
            returns_t, advantages_t = self._compute_gae(
                traj['rewards'], traj['values']
            )
            traj['returns'] = returns_t
            traj['advantages'] = advantages_t
            pending_trajs.append(traj)
            pending_rewards.append(float(traj['total_reward']))

            # ---- Advance batch index ----
            batch_idx += 1
            end_of_batch = batch_idx >= len(shuffled_batch)
            if end_of_batch:
                batch_idx = 0
                current_batch = next(batch_gen)
                # Shuffle the new batch before starting the next pass
                shuffled_batch = list(current_batch)
                np.random.shuffle(shuffled_batch)

            # ---- Decide whether to update now ----
            do_update = (not batch_update) or end_of_batch

            if do_update:
                # PPO update over accumulated trajectories (1 or full batch)
                self._ppo_update(pending_trajs)

                mean_train_reward = float(np.mean(pending_rewards))
                self.episode_rewards.append(mean_train_reward)
                recent_train_rewards.append(mean_train_reward)

                pending_trajs = []
                pending_rewards = []

                # ---- Validation evaluation (every validate_every updates) ----
                if validation_instances and (update + 1) % validate_every == 0:
                    val_reward = self.evaluate_on_validation(validation_instances, env)
                    self.validation_rewards.append(val_reward)

                update += 1

                # ---- Progress bar / log line ----
                avg_train = np.mean(recent_train_rewards) if recent_train_rewards else 0.0
                if use_tqdm:
                    pbar.set_postfix({
                        'train': f'{mean_train_reward:.3f}',
                        'train_ma': f'{avg_train:.3f}',
                        'val': f'{val_reward:.3f}',
                        'best_val': (
                            f'{self.best_val_reward:.3f}'
                            if self.best_val_reward != float('-inf')
                            else 'N/A'
                        ),
                        'best_tr': (
                            f'{self.best_train_moving_avg:.3f}'
                            if self.best_train_moving_avg != float('-inf')
                            else 'N/A'
                        ),
                    })
                    pbar.update(1)
                elif update % validate_every == 0:
                    best_val_str = (
                        f'{self.best_val_reward:.3f}'
                        if self.best_val_reward != float('-inf') else 'N/A'
                    )
                    best_tr_str = (
                        f'{self.best_train_moving_avg:.3f}'
                        if self.best_train_moving_avg != float('-inf') else 'N/A'
                    )
                    print(
                        f"[{update:>6}/{num_updates}] "
                        f"train={mean_train_reward:.3f}  "
                        f"train_ma={avg_train:.3f}  "
                        f"val={val_reward:.3f}  "
                        f"best_val={best_val_str}  "
                        f"best_tr={best_tr_str}",
                        flush=True,
                    )

                # ---- Save best model (by best mean val reward) ----
                if save_best and self.validation_rewards and val_reward > self.best_val_reward:
                    self.best_val_reward = val_reward
                    self.best_model_path = os.path.join(checkpoint_dir, "best_model_val.pth")
                    torch.save({
                        'agent_state_dict': self.agent.state_dict(),
                        'value_network_state_dict': self.value_network.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                    }, self.best_model_path)
                    self._save_training_data(
                        os.path.join(checkpoint_dir, "best_model_val_data.json")
                    )
                    self._save_plot(
                        os.path.join(checkpoint_dir, "best_model_val_progress.png")
                    )

                # ---- Save best model (by training MA) ----
                if save_best and len(recent_train_rewards) >= self.moving_avg_window:
                    train_moving_avg = np.mean(recent_train_rewards)
                    if train_moving_avg > self.best_train_moving_avg:
                        self.best_train_moving_avg = train_moving_avg
                        torch.save({
                            'agent_state_dict': self.agent.state_dict(),
                            'value_network_state_dict': self.value_network.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                        }, os.path.join(checkpoint_dir, "best_model_train.pth"))
                        self._save_training_data(
                            os.path.join(checkpoint_dir, "best_model_train_data.json")
                        )
                        self._save_plot(
                            os.path.join(checkpoint_dir, "best_model_train_progress.png")
                        )

                # ---- Periodic checkpoint ----
                if save_every and update % save_every == 0:
                    checkpoint_path = os.path.join(
                        checkpoint_dir, f"checkpoint_ep{update}.pth"
                    )
                    torch.save({
                        'agent_state_dict': self.agent.state_dict(),
                        'value_network_state_dict': self.value_network.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                    }, checkpoint_path)
                    self._save_training_data(
                        os.path.join(checkpoint_dir, f"checkpoint_ep{update}_data.json")
                    )
                    self._save_plot(
                        os.path.join(checkpoint_dir, f"checkpoint_ep{update}_progress.png")
                    )

        pbar.close() if use_tqdm else None
        os.makedirs(checkpoint_dir, exist_ok=True)
        self._save_training_data(os.path.join(checkpoint_dir, "final_training_data.json"))
    
    def _save_training_data(self, filepath: str):
        """Save training data (rewards and losses) to JSON file."""
        data = {
            'episode_rewards': self.episode_rewards,
            'validation_rewards': self.validation_rewards,
            'policy_losses': self.policy_losses,
            'value_losses': self.value_losses,
            'entropy_losses': self.entropy_losses,
            'num_updates': len(self.episode_rewards),
            'best_val_reward': (
                float(self.best_val_reward)
                if self.best_val_reward != float('-inf') else None
            ),
            'best_train_moving_avg': (
                float(self.best_train_moving_avg)
                if self.best_train_moving_avg != float('-inf') else None
            ),
            'moving_avg_window': self.moving_avg_window
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def _save_plot(self, filepath: str, window: int = None):
        """Save training progress plot (rewards and losses)."""
        if window is None:
            window = self.moving_avg_window

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # -- Training rewards --
        ax = axes[0, 0]
        ax.plot(self.episode_rewards, alpha=0.3, label='Train Reward', color='blue')
        if len(self.episode_rewards) >= window:
            ma = np.convolve(self.episode_rewards, np.ones(window) / window, mode='valid')
            ax.plot(range(window - 1, len(self.episode_rewards)), ma,
                    label=f'MA-{window}', linewidth=2, color='red')
        ax.set_xlabel('Update')
        ax.set_ylabel('Reward')
        ax.set_title('Training Rewards')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # -- Validation rewards --
        ax = axes[0, 1]
        if self.validation_rewards:
            ax.plot(self.validation_rewards, alpha=0.3, label='Val Reward', color='green')
            if len(self.validation_rewards) >= window:
                ma = np.convolve(
                    self.validation_rewards, np.ones(window) / window, mode='valid'
                )
                ax.plot(range(window - 1, len(self.validation_rewards)), ma,
                        label=f'MA-{window}', linewidth=2, color='darkgreen')
        ax.set_xlabel('Update')
        ax.set_ylabel('Reward')
        ax.set_title('Validation Rewards')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # -- Policy loss --
        ax = axes[0, 2]
        if self.policy_losses:
            ax.plot(self.policy_losses, alpha=0.6, label='Policy Loss', color='orange')
            if len(self.policy_losses) >= window:
                ma = np.convolve(self.policy_losses, np.ones(window) / window, mode='valid')
                ax.plot(range(window - 1, len(self.policy_losses)), ma,
                        label=f'MA-{window}', linewidth=2, color='darkred')
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('Policy Loss (PPO Clipped)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # -- Value loss --
        ax = axes[1, 0]
        if self.value_losses:
            ax.plot(self.value_losses, alpha=0.6, label='Value Loss', color='green')
            if len(self.value_losses) >= window:
                ma = np.convolve(self.value_losses, np.ones(window) / window, mode='valid')
                ax.plot(range(window - 1, len(self.value_losses)), ma,
                        label=f'MA-{window}', linewidth=2, color='darkgreen')
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('Value Loss (MSE)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # -- Entropy --
        ax = axes[1, 1]
        if self.entropy_losses:
            ax.plot(self.entropy_losses, alpha=0.6, label='Entropy', color='purple')
            if len(self.entropy_losses) >= window:
                ma = np.convolve(self.entropy_losses, np.ones(window) / window, mode='valid')
                ax.plot(range(window - 1, len(self.entropy_losses)), ma,
                        label=f'MA-{window}', linewidth=2, color='indigo')
        ax.set_xlabel('Update')
        ax.set_ylabel('Entropy')
        ax.set_title('Policy Entropy')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # -- Summary annotation --
        ax = axes[1, 2]
        ax.axis('off')
        val_str = (f"Best Val: {self.best_val_reward:.4f}"
                   if self.best_val_reward != float('-inf') else "Best Val: N/A")
        tr_str  = (f"Best Train MA-{window}: {self.best_train_moving_avg:.4f}"
                   if self.best_train_moving_avg != float('-inf') else f"Best Train MA-{window}: N/A")
        ax.text(
            0.5, 0.5,
            f"{val_str}\n{tr_str}",
            ha='center', va='center', fontsize=14,
            transform=ax.transAxes
        )

        plt.tight_layout()
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        plt.close(fig)

    def plot_training_progress(self, save_path: str = None, window: int = None):
        """Plot training progress (rewards and losses)."""
        if window is None:
            window = self.moving_avg_window

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # Training rewards
        ax = axes[0, 0]
        ax.plot(self.episode_rewards, alpha=0.3, label='Train Reward', color='blue')
        if len(self.episode_rewards) >= window:
            ma = np.convolve(self.episode_rewards, np.ones(window) / window, mode='valid')
            ax.plot(range(window - 1, len(self.episode_rewards)), ma,
                    label=f'MA-{window}', linewidth=2, color='red')
        ax.set_xlabel('Update')
        ax.set_ylabel('Reward')
        ax.set_title('Training Rewards')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Validation rewards
        ax = axes[0, 1]
        if self.validation_rewards:
            ax.plot(self.validation_rewards, alpha=0.3, label='Val Reward', color='green')
            if len(self.validation_rewards) >= window:
                ma = np.convolve(
                    self.validation_rewards, np.ones(window) / window, mode='valid'
                )
                ax.plot(range(window - 1, len(self.validation_rewards)), ma,
                        label=f'MA-{window}', linewidth=2, color='darkgreen')
        ax.set_xlabel('Update')
        ax.set_ylabel('Reward')
        ax.set_title('Validation Rewards')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Policy loss
        ax = axes[0, 2]
        if self.policy_losses:
            ax.plot(self.policy_losses, alpha=0.6, label='Policy Loss', color='orange')
            if len(self.policy_losses) >= window:
                ma = np.convolve(self.policy_losses, np.ones(window) / window, mode='valid')
                ax.plot(range(window - 1, len(self.policy_losses)), ma,
                        label=f'MA-{window}', linewidth=2, color='darkred')
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('Policy Loss (PPO Clipped)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Value loss
        ax = axes[1, 0]
        if self.value_losses:
            ax.plot(self.value_losses, alpha=0.6, label='Value Loss', color='green')
            if len(self.value_losses) >= window:
                ma = np.convolve(self.value_losses, np.ones(window) / window, mode='valid')
                ax.plot(range(window - 1, len(self.value_losses)), ma,
                        label=f'MA-{window}', linewidth=2, color='darkgreen')
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('Value Loss (MSE)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Entropy
        ax = axes[1, 1]
        if self.entropy_losses:
            ax.plot(self.entropy_losses, alpha=0.6, label='Entropy', color='purple')
            if len(self.entropy_losses) >= window:
                ma = np.convolve(self.entropy_losses, np.ones(window) / window, mode='valid')
                ax.plot(range(window - 1, len(self.entropy_losses)), ma,
                        label=f'MA-{window}', linewidth=2, color='indigo')
        ax.set_xlabel('Update')
        ax.set_ylabel('Entropy')
        ax.set_title('Policy Entropy')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Summary text
        ax = axes[1, 2]
        ax.axis('off')
        val_str = (f"Best Val: {self.best_val_reward:.4f}"
                   if self.best_val_reward != float('-inf') else "Best Val: N/A")
        tr_str  = (f"Best Train MA-{window}: {self.best_train_moving_avg:.4f}"
                   if self.best_train_moving_avg != float('-inf') else f"Best Train MA-{window}: N/A")
        ax.text(
            0.5, 0.5,
            f"{val_str}\n{tr_str}",
            ha='center', va='center', fontsize=14,
            transform=ax.transAxes
        )

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
        else:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train DualGNN agent for BAP using PPO (Proximal Policy Optimization)'
    )
    parser.add_argument('--num-updates', type=int, default=10000,
                        help='Number of PPO update steps (default: 10000)')
    parser.add_argument('--visits-per-set', type=int, default=5,
                        help='Times the full instance batch is visited before regenerating (default: 5)')
    parser.add_argument('--save-every', type=int, default=500,
                        help='Save checkpoint every N updates (default: 500)')
    parser.add_argument('--hidden-dim', type=int, default=64,
                        help='Hidden dimension of GNN layers (default: 64)')
    parser.add_argument('--num-layers', type=int, default=3,
                        help='Number of GNN layers (default: 3)')
    parser.add_argument('--learning-rate', type=float, default=1e-4,
                        help='Learning rate (default: 1e-4)')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='Discount factor (default: 0.99)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume training from this checkpoint .pth file (default: None)')
    parser.add_argument('--pretrained', type=str, default=None,
                        help='Path to a .pth checkpoint to use as pretrained weights. '
                             'Only the agent (and optionally value network) weights are loaded; '
                             'optimizer state and training history are NOT restored, so training '
                             'starts fresh. Mutually exclusive with --resume.')
    parser.add_argument('--gae-lambda', type=float, default=0.95,
                        help='GAE lambda parameter (default: 0.95)')
    parser.add_argument('--instances', type=str, default=None,
                        help='Directory with instance files (None = use generator)')
    parser.add_argument('--generator', action='store_true',
                        help='Use the built-in instance generator')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints (default: checkpoints)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['auto', 'cuda', 'mps', 'cpu'],
                        help='Device: auto, cuda, mps, or cpu (default: cpu)')
    parser.add_argument('--ppo-epochs', type=int, default=4,
                        help='PPO epochs per update (default: 4)')
    parser.add_argument('--clip-epsilon', type=float, default=0.2,
                        help='PPO clipping epsilon (default: 0.2)')
    parser.add_argument('--value-coef', type=float, default=0.5,
                        help='Value loss coefficient (default: 0.5)')
    parser.add_argument('--entropy-coef', type=float, default=0.01,
                        help='Entropy bonus coefficient (default: 0.01)')
    parser.add_argument('--max-grad-norm', type=float, default=0.5,
                        help='Max gradient norm (default: 0.5)')
    parser.add_argument('--validation-dir', type=str, default='instances-validation',
                        help='Directory with pre-generated validation instances (default: instances-validation)')
    parser.add_argument('--skip-streak-penalty', type=float, default=0.01,
                        help='Per-step penalty multiplied by the skip-action streak length (default: 0.0)')
    parser.add_argument('--normalization', type=str, default='wtsp',
                        choices=['wtsp', 'fcfs', 'spt', 'priority', 'lower_bound', 'none'],
                        help='Denominator for reward and wait_cost_norm feature: '
                             '"wtsp" (default), "fcfs", "spt", "priority", "lower_bound", or "none"')
    parser.add_argument('--batch', action='store_true',
                        help='Accumulate all rollouts in a batch before updating (default: update per instance)')
    parser.add_argument('--validate-every', type=int, default=1,
                        help='Evaluate on validation set every N updates (default: 1, set higher to reduce overhead)')
    parser.add_argument('--no-tqdm', action='store_true',
                        help='Disable tqdm progress bar and print a plain log line every '
                             '--validate-every updates instead (recommended for cluster jobs)')
    parser.add_argument('--dynamic-norms', action='store_true',
                        help='Normalise GNN features against remaining vessels only (dynamic) '
                             'instead of the full instance statistics (static, default)')
    parser.add_argument('--arrival-noise', type=str, default='none',
                        choices=['none', 'normal', 'uniform', 'skewed'],
                        help='Arrival-time uncertainty (uncertainty.py): instance arrival times '
                             'are the announced ETAs and the actual arrivals deviate from them '
                             'with this distribution (default: none, deterministic)')
    parser.add_argument('--noise-beta', type=float, default=3.0,
                        help='Std. dev. of the arrival deviation as a multiple of the mean '
                             'time between consecutive arrivals of the instance (default: 3)')
    parser.add_argument('--noise-seed', type=int, default=0,
                        help='Seed of the arrival-noise RNG for training episodes; validation '
                             'instance i always uses seed noise_seed + 1_000_000 + i (default: 0)')

    args = parser.parse_args()

    # Device selection
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = args.device

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device == 'cuda':
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    elif device == 'mps':
        torch.mps.manual_seed(args.seed)
        torch.mps.manual_seed_all(args.seed)

    print("\n" + "=" * 80)
    print("BAP SingleGNN Training - PPO Algorithm")
    print("=" * 80)
    print(f"Device              : {device.upper()}")
    if device == 'cuda':
        print(f"GPU                 : {torch.cuda.get_device_name(0)}")
        print(f"CUDA version        : {torch.version.cuda}")
    elif device == 'mps':
        print(f"                      Apple Silicon GPU (MPS)")
    print(f"Updates             : {args.num_updates}")
    print(f"Visits/set          : {args.visits_per_set}")
    print(f"Save every          : {args.save_every}")
    print(f"Hidden dim          : {args.hidden_dim}")
    print(f"Num layers          : {args.num_layers}")
    print(f"Learning rate       : {args.learning_rate}")
    print(f"Gamma               : {args.gamma}")
    print(f"GAE lambda          : {args.gae_lambda}")
    print(f"PPO epochs          : {args.ppo_epochs}")
    print(f"Clip epsilon        : {args.clip_epsilon}")
    print(f"Value coef          : {args.value_coef}")
    print(f"Entropy coef        : {args.entropy_coef}")
    print(f"Max grad norm       : {args.max_grad_norm}")
    print(f"Instances dir       : {args.instances}")
    print(f"Checkpoint dir      : {args.checkpoint_dir}")
    print(f"Random seed         : {args.seed}")
    print(f"Validation dir      : {args.validation_dir}")
    print(f"Skip streak penalty : {args.skip_streak_penalty}")
    print(f"Normalization       : {args.normalization}")
    print(f"Batch update        : {args.batch}")
    print(f"Validate every      : {args.validate_every}")
    print(f"Dynamic norms       : {args.dynamic_norms}")
    print(f"Progress bar        : {'tqdm' if not args.no_tqdm else 'plain (no tqdm)'}")
    if args.resume:
        print(f"Resume checkpoint   : {args.resume}")
    if args.pretrained:
        print(f"Pretrained weights  : {args.pretrained}")
    print("=" * 80 + "\n")

    # Training environment (generator mode by default)
    use_generator = args.generator or (args.instances is None)
    env_kwargs = dict(instance_directory=args.instances, generator=use_generator,
                      skip_streak_penalty=args.skip_streak_penalty,
                      normalization=args.normalization,
                      dynamic_norms=args.dynamic_norms)
    if args.arrival_noise == 'none':
        env = BAPEnvironment(**env_kwargs)
    else:
        from uncertainty import UncertainBAPEnvironment
        env = UncertainBAPEnvironment(**env_kwargs, distribution=args.arrival_noise,
                                      beta=args.noise_beta, noise_seed=args.noise_seed)
        print(f"Arrival noise       : {args.arrival_noise}, beta={args.noise_beta}, "
              f"seed={args.noise_seed}")

    # Validation set: load pre-generated instances from disk
    val_dir = args.validation_dir
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(
            f"Validation directory '{val_dir}' not found. "
            f"Generate it first with: python generator.py --validation"
        )
    val_files = sorted(
        f for f in os.listdir(val_dir) if f.endswith('.txt')
    )
    if not val_files:
        raise FileNotFoundError(
            f"No .txt files found in '{val_dir}'. "
            f"Generate them with: python generator.py --validation"
        )
    validation_instances = [
        BAPInstance.from_file(os.path.join(val_dir, f)) for f in val_files
    ]
    if args.arrival_noise != 'none':
        # fixed arrival realization per validation instance, so that checkpoint
        # selection always compares the policy on the same realizations
        for i, inst in enumerate(validation_instances):
            inst.noise_seed = args.noise_seed + 1_000_000 + i
    print(f"Validation set: {len(validation_instances)} instances loaded from '{val_dir}'\n")

    # Build model
    model = SingleGNNAgent(
        vessel_features_dim=4,
        berth_features_dim=3,
        edge_features_dim=6,        # [wtsp_score_norm, wait_cost_norm, valid, illegal_skip, future, handling_norm]
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers
    )

    # Trainer
    trainer = PPOTrainer(
        agent=model,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        device=device,
        ppo_epochs=args.ppo_epochs,
        clip_epsilon=args.clip_epsilon,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        max_grad_norm=args.max_grad_norm,
        moving_avg_window=100,
        visits_per_set=args.visits_per_set,
    )

    # Resume from checkpoint if requested
    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['agent_state_dict'])
        trainer.value_network.load_state_dict(ckpt['value_network_state_dict'])
        trainer.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        # Restore training history if available alongside (same dir, *_data.json)
        data_path = args.resume.replace('.pth', '_data.json')
        if os.path.isfile(data_path):
            with open(data_path) as f:
                saved = json.load(f)
            trainer.episode_rewards   = saved.get('episode_rewards', [])
            trainer.validation_rewards = saved.get('validation_rewards', [])
            trainer.policy_losses     = saved.get('policy_losses', [])
            trainer.value_losses      = saved.get('value_losses', [])
            trainer.entropy_losses    = saved.get('entropy_losses', [])
            trainer.best_val_reward   = saved.get('best_val_reward', float('-inf'))
            print(f"Resumed from '{args.resume}' "
                  f"({saved.get('num_updates', '?')} updates, "
                  f"best_val={trainer.best_val_reward:.4f})")
        else:
            print(f"Resumed weights from '{args.resume}' (no history data found)")

    # Load pretrained weights (agent only — fresh training run)
    if args.pretrained:
        if args.resume:
            raise ValueError("--pretrained and --resume are mutually exclusive.")
        if not os.path.isfile(args.pretrained):
            raise FileNotFoundError(f"Pretrained checkpoint not found: {args.pretrained}")
        ckpt = torch.load(args.pretrained, map_location=device)
        # Support both full PPO checkpoints and bare model-weight files
        agent_state = (
            ckpt.get('agent_state_dict') or
            ckpt.get('model_state_dict') or
            ckpt  # bare state_dict
        )
        model.load_state_dict(agent_state)
        # Load value network weights if present in the checkpoint
        if 'value_network_state_dict' in ckpt:
            trainer.value_network.load_state_dict(ckpt['value_network_state_dict'])
            print(f"Pretrained agent + value network loaded from '{args.pretrained}' "
                  f"(optimizer and history reset — fresh training run)")
        else:
            print(f"Pretrained agent weights loaded from '{args.pretrained}' "
                  f"(optimizer and history reset — fresh training run)")


    print(f"Model on: {next(model.parameters()).device}\n")

    # Train
    trainer.train(
        env=env,
        num_updates=args.num_updates,
        save_every=args.save_every,
        save_best=True,
        checkpoint_dir=args.checkpoint_dir,
        validation_instances=validation_instances,
        batch_update=args.batch,
        validate_every=args.validate_every,
        use_tqdm=not args.no_tqdm,
    )

    # Final plot
    trainer.plot_training_progress(
        save_path=os.path.join(args.checkpoint_dir, "final_training_progress.png")
    )
