"""
This module contains general-purpose neural network architectures. 
"""

import math

import numpy as np
import torch
from torch import nn

from gsim.include.neural_net import NeuralNet


class SirenDnn(nn.Module):
    """SIREN: MLP with sinusoidal activations (Sitzmann et al. 2020).

    The first hidden layer applies w0_first as a frequency scale; subsequent
    hidden layers use w0_hidden. The output layer is linear (no sine).
    """

    def __init__(self,
                 in_dim,
                 out_dim=1,
                 hidden_dim=256,
                 num_hidden_layers=3,
                 w0_first=30.0,
                 w0_hidden=1.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.w0_first = w0_first
        self.w0_hidden = w0_hidden

        dims = [in_dim] + [hidden_dim] * num_hidden_layers + [out_dim]
        self.l_layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self._init_siren_weights(in_dim)

        # Remember to call self.initialize() in the subclass after super
        # self.initialize()

    def _init_siren_weights(self, in_dim):
        # First layer: U(-1/in_dim, 1/in_dim)
        first_layer = self.l_layers[0]
        nn.init.uniform_(first_layer.weight, -1.0 / in_dim, 1.0 / in_dim)
        nn.init.zeros_(first_layer.bias)

        # Hidden layers: U(-sqrt(6/fan_in)/w0_hidden, +sqrt(6/fan_in)/w0_hidden)
        for layer in self.l_layers[1:-1]:
            fan_in = layer.weight.shape[1]
            bound = math.sqrt(6.0 / fan_in) / self.w0_hidden
            nn.init.uniform_(layer.weight, -bound, bound)
            nn.init.zeros_(layer.bias)

        # Output layer: same rule with w0=1
        output_layer = self.l_layers[-1]
        fan_in = output_layer.weight.shape[1]
        bound = math.sqrt(6.0 / fan_in)
        nn.init.uniform_(output_layer.weight, -bound, bound)
        nn.init.zeros_(output_layer.bias)

    def forward(self, x):
        """
         Args:
         
            - x: Tensor of shape (batch_size, in_dim)
        """
        x = torch.sin(self.w0_first * self.l_layers[0](x))
        for lin in self.l_layers[1:-1]:
            x = torch.sin(self.w0_hidden * lin(x))
        return self.l_layers[-1](x)
