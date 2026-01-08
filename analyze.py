"""
Analysis and visualization tools for superposition experiments.
Generates figures from the paper.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
from scipy import stats
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class SuperpositionAnalyzer:
    """Analyze and visualize superposition experiment results."""
    
    def __init__(self, results_path: str):
        """Load results from JSON file."""
        with open(results_path, 'r') as f:
            self.results = json.load(f)
    
    def compute_model_exponent(
        self,
        model_dims: np.ndarray,
        losses: np.ndarray,
        start_idx: int = 0
    ) -> Tuple[float, float, float]:
        """
        Fit loss as power law: L ∝ 1/m^α_m
        
        Returns:
            alpha_m: Model exponent
            r_squared: R² value
            intercept: Log-space intercept
        """
        log_m = np.log10(model_dims[start_idx:])
        log_loss = np.log10(losses[start_idx:])
        
        # Linear fit in log-log space
        slope, intercept, r_value, _, _ = stats.linregress(log_m, log_loss)
        alpha_m = -slope  # L ∝ m^(-α), so α = -slope
        r_squared = r_value ** 2
        
        return alpha_m, r_squared, intercept
    
    def plot_figure_1(self, save_path: str = None):
        """
        Recreate Figure 1: Scaling with model dimension for different regimes.
        """
        if 'strong_superposition' not in self.results:
            print("Large model results not found. Run train_large.py first.")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        distributions = {
            'exponential': ('blue', 'Exponential decay'),
            'power_law': ('orange', 'Power law decay'),
            'linear': ('green', 'Linear decay')
        }
        
        # Weak superposition (left panel)
        ax = axes[0]
        for dist, (color, label) in distributions.items():
            data = [r for r in self.results['weak_superposition'] 
                   if r['distribution'] == dist]
            if not data:
                continue
            
            model_dims = np.array([r['hyperparameters']['model_dim'] for r in data])
            losses = np.array([r['final_loss'] for r in data])
            errors = np.array([r['loss_std'] for r in data])
            
            # Sort by model dimension
            sort_idx = np.argsort(model_dims)
            model_dims = model_dims[sort_idx]
            losses = losses[sort_idx]
            errors = errors[sort_idx]
            
            ax.errorbar(model_dims, losses, yerr=errors, 
                       marker='o', label=label, color=color, capsize=3)
        
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Model dimension (m)', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Weak Superposition', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Strong superposition (right panel)
        ax = axes[1]
        for dist, (color, label) in distributions.items():
            data = [r for r in self.results['strong_superposition'] 
                   if r['distribution'] == dist]
            if not data:
                continue
            
            model_dims = np.array([r['hyperparameters']['model_dim'] for r in data])
            losses = np.array([r['final_loss'] for r in data])
            errors = np.array([r['loss_std'] for r in data])
            
            sort_idx = np.argsort(model_dims)
            model_dims = model_dims[sort_idx]
            losses = losses[sort_idx]
            errors = errors[sort_idx]
            
            ax.errorbar(model_dims, losses, yerr=errors,
                       marker='s', label=label, color=color, capsize=3)
            
            # Fit power law
            alpha_m, r2, _ = self.compute_model_exponent(model_dims, losses, start_idx=2)
            print(f"{dist} (strong): α_m = {alpha_m:.2f}, R² = {r2:.3f}")
        
        # Add reference line for 1/m
        m_ref = np.array([model_dims.min(), model_dims.max()])
        ax.plot(m_ref, 0.1 / m_ref, 'k--', alpha=0.5, label='1/m reference')
        
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Model dimension (m)', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Strong Superposition', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.show()
    
    def plot_superposition_control(self, save_path: str = None):
        """
        Plot showing how weight decay controls superposition (Figure 3b).
        """
        # Group by model_dim and alpha
        model_dims = sorted(set(r['hyperparameters']['model_dim'] 
                               for r in self.results))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for m in model_dims:
            # Get data for this model dimension at alpha=1
            data = [r for r in self.results 
                   if r['hyperparameters']['model_dim'] == m 
                   and abs(r['hyperparameters']['alpha'] - 1.0) < 0.01]
            
            if not data:
                continue
            
            gammas = np.array([r['hyperparameters']['gamma'] for r in data])
            phi_half = np.array([r['phi_half'] for r in data])
            
            sort_idx = np.argsort(gammas)
            gammas = gammas[sort_idx]
            phi_half = phi_half[sort_idx]
            
            ax.plot(gammas, phi_half, marker='o', label=f'm={m}')
        
        # Add reference lines
        data_dim = self.results[0]['hyperparameters']['data_dim']
        for m in model_dims:
            ax.axhline(m / data_dim, color='gray', linestyle=':', alpha=0.3)
        
        ax.set_xlabel('Weight decay (γ)', fontsize=12)
        ax.set_ylabel('Fraction represented (φ₁/₂)', fontsize=12)
        ax.set_title('Weight Decay Controls Superposition', fontsize=14)
        ax.legend(ncol=2)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.show()
    
    def plot_model_exponent_heatmap(self, save_path: str = None):
        """
        Create heatmap of model exponent vs alpha and gamma (Figure 9b).
        """
        # Extract unique values
        alphas = sorted(set(r['hyperparameters']['alpha'] for r in self.results))
        gammas = sorted(set(r['hyperparameters']['gamma'] for r in self.results))
        model_dims = sorted(set(r['hyperparameters']['model_dim'] 
                               for r in self.results))
        
        # Compute alpha_m for each (alpha, gamma) pair
        alpha_m_grid = np.zeros((len(alphas), len(gammas)))
        
        for i, alpha in enumerate(alphas):
            for j, gamma in enumerate(gammas):
                # Get all model dims for this (alpha, gamma)
                data = [r for r in self.results
                       if abs(r['hyperparameters']['alpha'] - alpha) < 0.01
                       and abs(r['hyperparameters']['gamma'] - gamma) < 0.01]
                
                if len(data) < 3:  # Need at least 3 points for fit
                    alpha_m_grid[i, j] = np.nan
                    continue
                
                dims = np.array([r['hyperparameters']['model_dim'] for r in data])
                losses = np.array([r['final_loss'] for r in data])
                
                sort_idx = np.argsort(dims)
                dims = dims[sort_idx]
                losses = losses[sort_idx]
                
                alpha_m, _, _ = self.compute_model_exponent(dims, losses)
                alpha_m_grid[i, j] = alpha_m
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(alpha_m_grid, aspect='auto', origin='lower',
                      extent=[gammas[0], gammas[-1], alphas[0], alphas[-1]],
                      cmap='viridis', vmin=0, vmax=2)
        
        ax.set_xlabel('Weight decay (γ)', fontsize=12)
        ax.set_ylabel('Data exponent (α)', fontsize=12)
        ax.set_title('Model Exponent α_m', fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('α_m', fontsize=12)
        
        # Add contour for alpha_m = 1
        cs = ax.contour(gammas, alphas, alpha_m_grid, levels=[1.0],
                       colors='red', linewidths=2)
        ax.clabel(cs, inline=True, fontsize=10)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.show()
    
    def plot_norm_distribution(self, gamma: float, alpha: float = 1.0,
                              model_dim: int = 100, save_path: str = None):
        """
        Plot row norm distribution for visualization (Figure 3a).
        """
        # Find matching result
        result = None
        for r in self.results:
            hp = r['hyperparameters']
            if (abs(hp['gamma'] - gamma) < 0.01 and
                abs(hp['alpha'] - alpha) < 0.01 and
                hp['model_dim'] == model_dim):
                result = r
                break
        
        if result is None:
            print(f"No result found for γ={gamma}, α={alpha}, m={model_dim}")
            return
        
        W_norms = np.array(result['W_norms'])
        data_dim = result['hyperparameters']['data_dim']
        
        # Sort by feature importance (first features are most important)
        feature_ranks = np.arange(1, data_dim + 1)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Left: Norm vs rank
        ax = axes[0]
        colors = plt.cm.viridis(W_norms / W_norms.max())
        ax.scatter(feature_ranks, W_norms, c=colors, s=1, alpha=0.5)
        ax.set_xlabel('Feature rank', fontsize=12)
        ax.set_ylabel('Row norm ||Wᵢ||₂', fontsize=12)
        ax.set_title(f'γ={gamma}, α={alpha}, m={model_dim}', fontsize=12)
        ax.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='Threshold 0.5')
        ax.axhline(1.0, color='orange', linestyle='--', alpha=0.5, label='Threshold 1.0')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Right: Histogram
        ax = axes[1]
        ax.hist(W_norms, bins=50, edgecolor='black', alpha=0.7)
        ax.axvline(0.5, color='red', linestyle='--', linewidth=2, label='Threshold 0.5')
        ax.axvline(1.0, color='orange', linestyle='--', linewidth=2, label='Threshold 1.0')
        ax.set_xlabel('Row norm ||Wᵢ||₂', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Norm Distribution', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.show()


def analyze_small_models(results_dir: str = 'results/small_models'):
    """Analyze small model experiments."""
    results_path = Path(results_dir) / 'results_final.json'
    
    if not results_path.exists():
        print(f"Results not found: {results_path}")
        print("Run: python train_small.py first")
        return
    
    analyzer = SuperpositionAnalyzer(str(results_path))
    
    print("\n" + "="*60)
    print("Generating visualizations for small models...")
    print("="*60)
    
    # Create output directory
    output_dir = Path(results_dir) / 'figures'
    output_dir.mkdir(exist_ok=True)
    
    # Plot superposition control
    print("\n1. Superposition control (Figure 3b)")
    analyzer.plot_superposition_control(
        save_path=output_dir / 'superposition_control.png'
    )
    
    # Plot model exponent heatmap
    print("\n2. Model exponent heatmap (Figure 9b)")
    analyzer.plot_model_exponent_heatmap(
        save_path=output_dir / 'model_exponent_heatmap.png'
    )
    
    # Plot norm distributions (using parameters from quick test)
    
    print("\n3. Norm distributions (Figure 3a)")
    analyzer.plot_norm_distribution(
        gamma=-0.56, alpha=1.0, model_dim=63,  # Changed to available params
        save_path=output_dir / 'norm_dist_strong.png'
    )
    analyzer.plot_norm_distribution(
        gamma=0.56, alpha=1.0, model_dim=63,  # Changed to available params
        save_path=output_dir / 'norm_dist_weak.png'
    )
    
    print(f"\n✓ Analysis complete! Figures saved to: {output_dir}")


def analyze_large_models(results_dir: str = 'results/large_models'):
    """Analyze large model scaling experiments."""
    results_path = Path(results_dir) / 'scaling_results.json'
    
    if not results_path.exists():
        print(f"Results not found: {results_path}")
        print("Run: python train_large.py first")
        return
    
    analyzer = SuperpositionAnalyzer(str(results_path))
    
    print("\n" + "="*60)
    print("Generating visualizations for large models...")
    print("="*60)
    
    output_dir = Path(results_dir) / 'figures'
    output_dir.mkdir(exist_ok=True)
    
    # Plot main scaling figure
    print("\n1. Scaling with model dimension (Figure 1)")
    analyzer.plot_figure_1(
        save_path=output_dir / 'scaling_figure.png'
    )
    
    print(f"\n✓ Analysis complete! Figures saved to: {output_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze experiment results')
    parser.add_argument('--type', choices=['small', 'large', 'both'],
                       default='both', help='Which experiments to analyze')
    
    args = parser.parse_args()
    
    if args.type in ['small', 'both']:
        analyze_small_models()
    
    if args.type in ['large', 'both']:
        analyze_large_models()