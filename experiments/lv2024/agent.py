import copy
import random

import torch
import torch.nn as nn

ACTION_NUMBER = 5  # Number of heuristics available to the agent


class LvAgent:
    """
    DQN agent that selects among ACTION_NUMBER heuristics at each decision step.

    At every step the agent:
      1. Observes a state vector s from the environment.
      2. Picks heuristic a = argmax_a Q_online(s, a)  — or uniform-random with prob ε.
      3. The environment applies that heuristic to produce one vessel-berth assignment.
      4. The resulting transition (s, a, r, s', done) is stored in the Trainer's replay buffer.
      5. After each gradient step the target network is hard-copied from the online network
         every `target_update_freq` steps: θ_target ← θ_online.

    Epsilon decays multiplicatively after every call to `update()`.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str,
        gamma: float = 0.99,
        epsilon_start: float = 0.99,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        target_update_freq: int = 20,
    ):
        """
        Args:
            model:               Online Q-network (QNetwork instance).
            optimizer:           Torch optimizer wrapping model parameters.
            device:              'cpu' or 'cuda'.
            gamma:               Discount factor γ.
            epsilon_start:       Initial exploration rate ε.
            epsilon_end:         Minimum exploration rate.
            epsilon_decay:       Multiplicative decay applied to ε after each update step.
            target_update_freq:  Hard-copy online → target every this many update steps.
        """
        self.model              = model.to(device)
        self.target_model       = copy.deepcopy(model).to(device)
        self.target_model.eval()

        self.optimizer          = optimizer
        self.device             = device
        self.gamma              = gamma
        self.epsilon            = epsilon_start
        self.epsilon_end        = epsilon_end
        self.epsilon_decay      = epsilon_decay
        self.target_update_freq = target_update_freq
        self._update_count      = 0

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state: torch.Tensor, deterministic: bool = False) -> int:
        """
        ε-greedy heuristic selection.

        Args:
            state:        1-D tensor [state_dim] or 2-D [1, state_dim].
            deterministic: If True always choose greedily (for evaluation).
        Returns:
            Heuristic index ∈ [0, ACTION_NUMBER).
        """
        if not deterministic and random.random() < self.epsilon:
            return random.randint(0, ACTION_NUMBER - 1)

        if state.dim() == 1:
            state = state.unsqueeze(0)          # [1, state_dim]
        state = state.to(self.device)

        self.model.eval()
        with torch.no_grad():
            q_values = self.model(state)        # [1, ACTION_NUMBER]
        self.model.train()

        return int(q_values.argmax(dim=-1).item())

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def update(self, batch: list) -> float:
        """
        One gradient step of DQN on a mini-batch sampled from the replay buffer.

        Bellman target:
            y = r  +  γ · max_{a'} Q_target(s', a')  ·  (1 − done)

        Args:
            batch: list of (state, action, reward, next_state, done) tuples
                   where state / next_state are 1-D float tensors.
        Returns:
            Scalar MSE loss value.
        """
        states, actions, rewards, next_states, dones = zip(*batch)

        states      = torch.stack(states).to(self.device)            # [B, state_dim]
        actions     = torch.tensor(actions,  dtype=torch.long,    device=self.device)  # [B]
        rewards     = torch.tensor(rewards,  dtype=torch.float32, device=self.device)  # [B]
        next_states = torch.stack(next_states).to(self.device)        # [B, state_dim]
        dones       = torch.tensor(dones,    dtype=torch.float32, device=self.device)  # [B]

        # Q(s, a) — online network, only the chosen action's value
        q_pred = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)  # [B]

        # max_a' Q_target(s', a') — frozen target network
        with torch.no_grad():
            q_next   = self.target_model(next_states).max(dim=1).values          # [B]
            q_target = rewards + self.gamma * q_next * (1.0 - dones)            # [B]

        loss = nn.functional.mse_loss(q_pred, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.optimizer.step()

        # ε decay
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # Hard target-network update
        self._update_count += 1
        if self._update_count % self.target_update_freq == 0:
            self.update_target()

        return loss.item()

    def update_target(self):
        """Hard copy: θ_target ← θ_online."""
        self.target_model.load_state_dict(self.model.state_dict())

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_model(self, path: str):
        torch.save({
            'model_state_dict':     self.model.state_dict(),
            'target_state_dict':    self.target_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon':              self.epsilon,
            'update_count':         self._update_count,
        }, path)

    def load_model(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.target_model.load_state_dict(ckpt['target_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        self.epsilon       = ckpt.get('epsilon',      self.epsilon)
        self._update_count = ckpt.get('update_count', 0)
    