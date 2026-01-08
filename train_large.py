"""
Training script for large toy models (n=10240) across ~2 orders of magnitude.
Corresponds to exp-17.py in the original code.
"""

import torch
import torch.optim as optim
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import argparse

from toy_model import (
    SuperpositionToyModel,
    generate_data,
    get_feature_frequencies,
    DecoupledWeightDecay,
    cosine_schedule
)


def train_large_model(
    data_dim: int,
    model_dim: int,
    distribution: str,
    gamma: float,
    alpha: float = 1.2,  # For power law
    batch_size: int = 4096,
    total_steps: int = 20000,
    lr_base: float = 0.02,
    device: str = 'cuda',
    verbose: bool = True
):
    """
    Train large toy model for scaling analysis.
    
    Args:
        data_dim: Number of features (n=10240)
        model_dim: Hidden dimension (m)
        distribution: 'power_law', 'exponential', or 'linear'
        gamma: Weight decay (-1.0 for strong superposition, 0.1 for weak)
        alpha: Exponent for distribution control
        batch_size: Training batch size
        total_steps: Total training steps
        lr_base: Base learning rate
        device: Training device
        verbose: Show progress
    """
    print(f"\nTraining: n={data_dim}, m={model_dim}, dist={distribution}, γ={gamma}")
    
    # Initialize model
    model = SuperpositionToyModel(data_dim, model_dim).to(device)
    
    # Get feature frequencies based on distribution
    if distribution == 'exponential':
        # Use λ = 400 as in paper
        feature_probs = get_feature_frequencies(
            data_dim, 'exponential', alpha=data_dim/400, activation_density=1.0
        ).to(device)
    elif distribution == 'power_law':
        feature_probs = get_feature_frequencies(
            data_dim, 'power_law', alpha=alpha, activation_density=1.0
        ).to(device)
    elif distribution == 'linear':
        feature_probs = get_feature_frequencies(
            data_dim, 'linear', activation_density=1.0
        ).to(device)
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    
    # Scale learning rate with model dimension
    lr_W = lr_base * (8 / model_dim) ** 0.25
    lr_b = 2.0 / model_dim
    
    # Setup optimizer
    optimizer = optim.AdamW([
        {'params': [model.W], 'lr': lr_W, 'weight_decay': 0.0},
        {'params': [model.b], 'lr': lr_b, 'weight_decay': 0.0}
    ])
    
    # Weight decay handler
    weight_decay = DecoupledWeightDecay(gamma)
    
    # Training
    warmup_steps = int(0.05 * total_steps)
    losses = []
    
    for step in tqdm(range(total_steps), disable=not verbose):
        # Generate batch
        x = generate_data(batch_size, data_dim, feature_probs, device)
        
        # Forward
        y = model(x)
        loss = model.compute_loss(x, y)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Apply weight decay to W
        with torch.no_grad():
            current_lr = cosine_schedule(
                step, total_steps, lr_W, lr_min=0.0, warmup_steps=warmup_steps
            )
            model.W.data = weight_decay.apply(model.W.data, current_lr)
        
        # Update LRs
        for param_group in optimizer.param_groups:
            if param_group['params'][0] is model.W:
                param_group['lr'] = current_lr
            else:
                param_group['lr'] = lr_b * (current_lr / lr_W)
        
        losses.append(loss.item())
    
    # Evaluate
    model.eval()
    with torch.no_grad():
        test_losses = []
        for _ in range(100):
            x_test = generate_data(batch_size, data_dim, feature_probs, device)
            y_test = model(x_test)
            test_loss = model.compute_loss(x_test, y_test)
            test_losses.append(test_loss.item())
        
        final_loss = np.mean(test_losses)
        loss_std = np.std(test_losses)
    
    # Metrics
    with torch.no_grad():
        W_norms = torch.norm(model.W, dim=1).cpu().numpy()
        phi_half = (W_norms > 0.5).sum() / data_dim
        phi_one = (W_norms > 1.0).sum() / data_dim
    
    print(f"Final loss: {final_loss:.6f} ± {loss_std:.6f}")
    print(f"φ_1/2: {phi_half:.4f}, φ_1: {phi_one:.4f}")
    
    return {
        'final_loss': final_loss,
        'loss_std': loss_std,
        'W_norms': W_norms,
        'phi_half': phi_half,
        'phi_one': phi_one,
        'train_losses': losses,
        'hyperparameters': {
            'data_dim': data_dim,
            'model_dim': model_dim,
            'distribution': distribution,
            'gamma': gamma,
            'alpha': alpha
        }
    }


def run_scaling_experiments(
    data_dim: int = 10240,
    distributions: list = None,
    output_dir: str = 'results/large_models',
    device: str = 'cuda'
):
    """
    Run experiments for Figure 1 (scaling across ~2 orders of magnitude).
    """
    if distributions is None:
        distributions = ['exponential', 'power_law', 'linear']
    
    # Model dimensions: 2^3 to 2^10
    model_dims = [2**i for i in range(3, 11)]  # [8, 16, 32, 64, 128, 256, 512, 1024]
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results = {
        'strong_superposition': [],
        'weak_superposition': []
    }
    
    for dist in distributions:
        print(f"\n{'='*60}")
        print(f"Distribution: {dist}")
        print(f"{'='*60}")
        
        # Strong superposition (γ = -1.0)
        print("\n--- Strong Superposition (γ = -1.0) ---")
        for m in model_dims:
            result = train_large_model(
                data_dim=data_dim,
                model_dim=m,
                distribution=dist,
                gamma=-1.0,
                device=device
            )
            result['regime'] = 'strong'
            result['distribution'] = dist
            results['strong_superposition'].append(result)
        
        # Weak superposition (γ = 0.1)
        print("\n--- Weak Superposition (γ = 0.1) ---")
        for m in model_dims:
            result = train_large_model(
                data_dim=data_dim,
                model_dim=m,
                distribution=dist,
                gamma=0.1,
                device=device
            )
            result['regime'] = 'weak'
            result['distribution'] = dist
            results['weak_superposition'].append(result)
    
    # Save results
    # Save losses only (W_norms are too large)
    save_results = {
        'strong_superposition': [],
        'weak_superposition': []
    }
    
    for regime in ['strong_superposition', 'weak_superposition']:
        for r in results[regime]:
            save_r = {k: v for k, v in r.items() if k != 'W_norms'}
            save_r['W_norm_stats'] = {
                'mean': float(np.mean(r['W_norms'])),
                'std': float(np.std(r['W_norms'])),
                'min': float(np.min(r['W_norms'])),
                'max': float(np.max(r['W_norms']))
            }
            save_results[regime].append(save_r)
    
    with open(output_path / 'scaling_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    
    print(f"\n✓ Scaling experiments complete! Results: {output_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train large toy models for scaling analysis'
    )
    parser.add_argument('--data_dim', type=int, default=10240)
    parser.add_argument('--output_dir', type=str, default='results/large_models')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--distributions', nargs='+',
                        default=['exponential', 'power_law', 'linear'])
    parser.add_argument('--quick_test', action='store_true')
    
    args = parser.parse_args()
    
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    if args.quick_test:
        print("Quick test mode - using smaller data dimension")
        args.data_dim = 1000
    
    run_scaling_experiments(
        data_dim=args.data_dim,
        distributions=args.distributions,
        output_dir=args.output_dir,
        device=device
    )