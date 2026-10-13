import torch
import torch.nn as nn
from typing import Tuple

ACTION_NUMBER = 5  # Number of heuristics available to the agent


class QNetwork(nn.Module):
    """
    Fully-connected Q-network that maps a state feature vector to Q-values
    for each of the ACTION_NUMBER heuristics.

    The network is used both as the online Q-network and as the frozen
    target network (hard-copy update).

    Architecture (default): Linear → ReLU → Linear → ReLU → Linear → ReLU → Linear
                             input_dim → 512 → 256 → 128 → output_dim
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = ACTION_NUMBER,
        hidden_dims: Tuple[int, ...] = (512, 256, 128),
    ):
        """
        Args:
            input_dim:   Dimension of the state feature vector produced by the environment.
            output_dim:  Number of Q-values to output (default = ACTION_NUMBER = 5).
            hidden_dims: Sequence of hidden-layer sizes.
        """
        super().__init__()
        layers = []
        prev = input_dim
        layers.append(nn.LayerNorm(prev))
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: State tensor of shape [batch, input_dim] or [input_dim].
        Returns:
            Q-values of shape [batch, output_dim] or [output_dim].
        """
        return self.net(x)