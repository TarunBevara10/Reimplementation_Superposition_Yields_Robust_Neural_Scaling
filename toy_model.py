"""
Superposition Yields Robust Neural Scaling - Main Implementation
Based on: https://arxiv.org/abs/2404.02905

This file contains the core toy model implementation.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class SuperpositionToyModel(nn.Module):
    """
    Toy model for studying superposition in neural networks.
    
    Architecture: x -> W^T -> h -> W -> y (with ReLU and bias)
    Loss: MSE between recovered y and original x
    """
    
    def __init__(self, data_dim: int, model_dim: int):
        """
        Args:
            data_dim (n): Number of features in data
            model_dim (m): Hidden dimension (bottleneck)
        """
        super().__init__()
        self.data_dim = data_dim
        self.model_dim = model_dim
        
        # Weight matrix W: n x m
        self.W = nn.Parameter(torch.randn(data_dim, model_dim) * 0.01)
        # Bias vector b: n
        self.b = nn.Parameter(torch.zeros(data_dim))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: encode to hidden space and decode back.
        
        Args:
            x: Input tensor [batch_size, data_dim]
            
        Returns:
            y: Recovered output [batch_size, data_dim]
        """
        # Encode: h = W^T @ x
        h = torch.matmul(x, self.W)  # [batch, model_dim]
        
        # Decode: y = ReLU(W @ h + b)
        y = torch.matmul(h, self.W.T) + self.b  # [batch, data_dim]
        y = torch.relu(y)
        
        return y
    
    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """MSE loss between input and recovered output."""
        return torch.mean((y - x) ** 2)


def generate_data(
    batch_size: int,
    data_dim: int,
    feature_probs: torch.Tensor,
    device: str = 'cpu'
) -> torch.Tensor:
    """
    Generate synthetic data with sparse feature activations.
    
    Args:
        batch_size: Number of samples
        data_dim: Number of features (n)
        feature_probs: Probability of each feature being active [data_dim]
        device: Device to create tensor on
        
    Returns:
        x: Data tensor [batch_size, data_dim]
    """
    # Sample feature activations: Bernoulli(p_i)
    u = torch.rand(batch_size, data_dim, device=device)
    activations = (u < feature_probs.unsqueeze(0)).float()
    
    # Sample feature values: Uniform(0, 2)
    values = torch.rand(batch_size, data_dim, device=device) * 2
    
    # Combine: x_i = u_i * v_i
    x = activations * values
    
    return x


def get_feature_frequencies(
    data_dim: int,
    distribution: str = 'power_law',
    alpha: float = 1.0,
    activation_density: float = 1.0
) -> torch.Tensor:
    """
    Generate feature frequency distribution.
    
    Args:
        data_dim: Number of features (n)
        distribution: Type of distribution ('power_law', 'exponential', 'linear')
        alpha: Exponent for power law (p_i ∝ 1/i^α)
        activation_density: Expected number of active features per sample
        
    Returns:
        probs: Feature probabilities [data_dim]
    """
    ranks = torch.arange(1, data_dim + 1, dtype=torch.float32)
    
    if distribution == 'power_law':
        # p_i ∝ 1/i^α
        probs = 1.0 / (ranks ** alpha)
    elif distribution == 'exponential':
        # p_i ∝ exp(-i/λ), using λ = data_dim/α for control
        probs = torch.exp(-ranks / (data_dim / alpha))
    elif distribution == 'linear':
        # p_i ∝ (n - i + 1)
        probs = data_dim - ranks + 1
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    
    # Normalize to achieve target activation density
    probs = probs / probs.sum() * activation_density
    
    # Ensure all probabilities are <= 1
    probs = torch.clamp(probs, max=1.0)
    
    return probs


class DecoupledWeightDecay:
    """
    Custom weight decay that can encourage or discourage superposition.
    
    Positive γ: Regular weight decay (discourages superposition)
    Negative γ: Encourages unit norm (encourages superposition)
    """
    
    def __init__(self, gamma: float):
        self.gamma = gamma
        
    def apply(self, W: torch.Tensor, lr: float) -> torch.Tensor:
        """
        Apply decoupled weight decay to weight matrix.
        
        Args:
            W: Weight matrix [data_dim, model_dim]
            lr: Learning rate
            
        Returns:
            Updated W
        """
        if self.gamma >= 0:
            # Standard weight decay
            W = W - lr * self.gamma * W
        else:
            # Encourage unit norm rows
            row_norms = torch.norm(W, dim=1, keepdim=True)
            # Gradient of (||W_i||_2 - 1)^2
            grad = 2 * W * (1 / row_norms - 1)
            W = W - lr * (-self.gamma) * grad
            
        return W


def cosine_schedule(
    step: int,
    total_steps: int,
    lr_max: float,
    lr_min: float = 0.0,
    warmup_steps: int = 0
) -> float:
    """
    Cosine learning rate schedule with warmup.
    
    Args:
        step: Current training step
        total_steps: Total training steps
        lr_max: Maximum learning rate
        lr_min: Minimum learning rate
        warmup_steps: Number of warmup steps
        
    Returns:
        Current learning rate
    """
    if step < warmup_steps:
        return lr_max * (step / warmup_steps)
    
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * progress))
    
    return lr


if __name__ == "__main__":
    # Quick test
    print("Testing SuperpositionToyModel...")
    
    model = SuperpositionToyModel(data_dim=100, model_dim=10)
    probs = get_feature_frequencies(100, 'power_law', alpha=1.0)
    x = generate_data(32, 100, probs)
    y = model(x)
    loss = model.compute_loss(x, y)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Loss: {loss.item():.4f}")
    print("✓ Model working correctly!")