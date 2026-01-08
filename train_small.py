"""
Training script for small toy models (n=1000) with systematic parameter sweeps.
Corresponds to exp-10.py, exp-10-3.py in the original code.
"""

import torch
import torch.optim as optim
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import argparse
from typing import Dict, List

from toy_model import (
    SuperpositionToyModel,
    generate_data,
    get_feature_frequencies,
    DecoupledWeightDecay,
    cosine_schedule
)


def train_model(
    data_dim: int,
    model_dim: int,
    alpha: float,
    gamma: float,
    activation_density: float = 1.0,
    batch_size: int = 4096,
    total_steps: int = 20000,
    lr_W: float = 0.01,
    lr_b: float = 2.0,
    warmup_steps: int = 1000,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    verbose: bool = False
) -> Dict:
    """
    Train a single toy model with given hyperparameters.
    
    Args:
        data_dim: Number of features (n)
        model_dim: Hidden dimension (m)
        alpha: Data exponent for power law distribution
        gamma: Weight decay parameter
        activation_density: Expected active features per sample
        batch_size: Training batch size
        total_steps: Total training steps
        lr_W: Base learning rate for W
        lr_b: Base learning rate for b (scaled by 1/m)
        warmup_steps: Warmup steps for learning rate
        device: Device to train on
        verbose: Print training progress
        
    Returns:
        Dictionary with training results
    """
    # Initialize model
    model = SuperpositionToyModel(data_dim, model_dim).to(device)
    
    # Get feature frequencies
    feature_probs = get_feature_frequencies(
        data_dim, 'power_law', alpha, activation_density
    ).to(device)
    
    # Setup optimizer (separate param groups for W and b)
    optimizer = optim.AdamW([
        {'params': [model.W], 'lr': lr_W, 'weight_decay': 0.0},
        {'params': [model.b], 'lr': lr_b / model_dim, 'weight_decay': 0.0}
    ])
    
    # Weight decay handler
    weight_decay = DecoupledWeightDecay(gamma)
    
    # Training loop
    losses = []
    
    iterator = tqdm(range(total_steps), disable=not verbose)
    for step in iterator:
        # Generate batch
        x = generate_data(batch_size, data_dim, feature_probs, device)
        
        # Forward pass
        y = model(x)
        loss = model.compute_loss(x, y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Apply custom weight decay to W only
        with torch.no_grad():
            current_lr = cosine_schedule(
                step, total_steps, lr_W, lr_min=0.0, warmup_steps=warmup_steps
            )
            model.W.data = weight_decay.apply(model.W.data, current_lr)
        
        # Update learning rates
        for param_group in optimizer.param_groups:
            if param_group['params'][0] is model.W:
                param_group['lr'] = current_lr
            else:  # bias
                param_group['lr'] = (lr_b / model_dim) * (current_lr / lr_W)
        
        losses.append(loss.item())
        
        if verbose and (step + 1) % 1000 == 0:
            iterator.set_postfix({'loss': loss.item()})
    
    # Evaluate on test set (larger batch)
    model.eval()
    with torch.no_grad():
        test_batches = []
        for _ in range(100):
            x_test = generate_data(batch_size, data_dim, feature_probs, device)
            y_test = model(x_test)
            test_loss = model.compute_loss(x_test, y_test)
            test_batches.append(test_loss.item())
        
        final_loss = np.mean(test_batches)
        loss_std = np.std(test_batches)
    
    # Calculate representation metrics
    with torch.no_grad():
        W_norms = torch.norm(model.W, dim=1).cpu().numpy()
        phi_half = (W_norms > 0.5).sum() / data_dim
        phi_one = (W_norms > 1.0).sum() / data_dim
    
    results = {
        'final_loss': final_loss,
        'loss_std': loss_std,
        'train_losses': losses[-100:],  # Last 100 steps
        'phi_half': phi_half,
        'phi_one': phi_one,
        'W_norms': W_norms.tolist(),
        'hyperparameters': {
            'data_dim': data_dim,
            'model_dim': model_dim,
            'alpha': alpha,
            'gamma': gamma,
            'activation_density': activation_density
        }
    }
    
    return results


def sweep_parameters(
    data_dim: int = 1000,
    model_dims: List[int] = None,
    alphas: np.ndarray = None,
    gammas: np.ndarray = None,
    output_dir: str = 'results/small_models',
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
):
    """
    Systematic parameter sweep for small toy models.
    
    This replicates the experiments in Figure 3, 4, 5 of the paper.
    """
    # Default parameters from paper
    if model_dims is None:
        model_dims = [10, 15, 25, 39, 63, 100]
    if alphas is None:
        alphas = np.linspace(0, 2, 17)
    if gammas is None:
        gammas = np.linspace(-1.0, 1.0, 10)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    config = {
        'data_dim': data_dim,
        'model_dims': model_dims,
        'alphas': alphas.tolist(),
        'gammas': gammas.tolist()
    }
    with open(output_path / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # Run sweep
    total_runs = len(model_dims) * len(alphas) * len(gammas)
    print(f"Starting parameter sweep: {total_runs} total runs")
    print(f"Model dimensions: {model_dims}")
    print(f"Alpha range: [{alphas.min():.2f}, {alphas.max():.2f}]")
    print(f"Gamma range: [{gammas.min():.2f}, {gammas.max():.2f}]")
    print(f"Device: {device}")
    
    all_results = []
    
    with tqdm(total=total_runs) as pbar:
        for m in model_dims:
            for alpha in alphas:
                for gamma in gammas:
                    pbar.set_description(
                        f"m={m}, α={alpha:.2f}, γ={gamma:.2f}"
                    )
                    
                    result = train_model(
                        data_dim=data_dim,
                        model_dim=m,
                        alpha=alpha,
                        gamma=gamma,
                        device=device,
                        verbose=False
                    )
                    
                    all_results.append(result)
                    pbar.update(1)
                    
                    # Save intermediate results
                    if len(all_results) % 100 == 0:
                        temp_file = output_path / 'results_temp.json'
                        with open(temp_file, 'w') as f:
                            json.dump(all_results, f)
    
    # Save final results
    with open(output_path / 'results_final.json', 'w') as f:
        json.dump(all_results, f)
    
    print(f"\n✓ Sweep complete! Results saved to {output_path}")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train small toy models with parameter sweep'
    )
    parser.add_argument('--data_dim', type=int, default=1000)
    parser.add_argument('--output_dir', type=str, default='results/small_models')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--quick_test', action='store_true',
                        help='Run quick test with fewer parameters')
    
    args = parser.parse_args()
    
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    if args.quick_test:
        print("Running quick test...")
        model_dims = [10, 25, 63]
        alphas = np.linspace(0, 2, 5)
        gammas = np.linspace(-1.0, 1.0, 5)
    else:
        model_dims = None
        alphas = None
        gammas = None
    
    sweep_parameters(
        data_dim=args.data_dim,
        model_dims=model_dims,
        alphas=alphas,
        gammas=gammas,
        output_dir=args.output_dir,
        device=device
    )