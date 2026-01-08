# Superposition Yields Robust Neural Scaling

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

Complete reimplementation of ["Superposition Yields Robust Neural Scaling"](https://arxiv.org/abs/2404.02905) by Liu, Liu, and Gore (NeurIPS 2025).

## 📖 Overview

This repository contains a full implementation of the toy model experiments demonstrating how **representation superposition** drives neural scaling laws in large language models. The key findings:

1. **Weak superposition**: Loss follows a power law only if feature frequencies are power-law distributed
2. **Strong superposition**: Loss generically scales as 1/m (inverse model dimension) due to geometric overlaps
3. **LLMs operate in strong superposition** with ~1/m scaling behavior

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/superposition-scaling.git
cd superposition-scaling

# Install dependencies
pip install torch numpy matplotlib seaborn scipy tqdm
```

### Running Experiments

#### 1. Small Toy Models (Figure 3, 4, 5, 9)

```bash
# Full parameter sweep (n=1000, ~17 hours on GPU)
python train_small.py

# Quick test (~30 minutes)
python train_small.py --quick_test
```

#### 2. Large Toy Models (Figure 1)

```bash
# Full scaling experiments (n=10240, ~8 hours on GPU)
python train_large.py

# Quick test with smaller n
python train_large.py --quick_test
```

#### 3. Generate Figures

```bash
# Analyze results and create all figures
python analyze.py --type both

# Analyze only small models
python analyze.py --type small

# Analyze only large models
python analyze.py --type large
```

## 📁 Project Structure

```
superposition-scaling/
├── toy_model.py              # Core model implementation
├── train_small.py            # Small model experiments (n=1000)
├── train_large.py            # Large model experiments (n=10240)
├── analyze.py                # Analysis and visualization
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── results/                  # Experiment results (created during runs)
    ├── small_models/
    │   ├── config.json
    │   ├── results_final.json
    │   └── figures/
    └── large_models/
        ├── scaling_results.json
        └── figures/
```

## 🔬 Key Components

### Toy Model Architecture

The model learns representations by recovering data:
- **Input**: x ∈ ℝⁿ (sparse feature vector)
- **Encoding**: h = W^T x (bottleneck: m ≪ n)
- **Decoding**: y = ReLU(Wh + b)
- **Loss**: MSE(x, y)

### Data Generation

Features follow different frequency distributions:
- **Power law**: pᵢ ∝ 1/iᵅ (Zipf's law, α=1 for natural language)
- **Exponential**: pᵢ ∝ exp(-i/λ)
- **Linear**: pᵢ ∝ n - i + 1

Each feature activates with probability pᵢ and takes value from U(0,2).

### Controlling Superposition

**Decoupled weight decay** parameter γ:
- **γ > 0**: Regular weight decay → weak superposition
- **γ < 0**: Encourages unit norm → strong superposition

Update rule:
```
γ ≥ 0: Wᵢ = Wᵢ - η·γ·Wᵢ
γ < 0: Wᵢ = Wᵢ - η·γ·Wᵢ·(1/||Wᵢ||₂ - 1)
```

## 📊 Reproducing Paper Results

### Figure 1: Scaling with Model Dimension

**Weak superposition** (γ=0.1):
- Power law features → power law loss
- Exponential/linear features → non-power law loss

**Strong superposition** (γ=-1.0):
- All distributions → robust 1/m loss scaling
- αₘ ≈ 1 across different feature frequencies

```bash
python train_large.py --data_dim 10240
python analyze.py --type large
```

### Figure 3: Weight Decay Controls Superposition

Shows fraction of represented features (φ₁/₂) vs weight decay:
- Large γ → φ₁/₂ ≈ m/n (weak superposition)
- Small γ → φ₁/₂ ≈ 1 (strong superposition)

```bash
python train_small.py
python analyze.py --type small
```

### Figure 9: Model Exponent Heatmap

2D map of αₘ (model exponent) vs:
- **x-axis**: Weight decay γ
- **y-axis**: Data exponent α

Shows three regimes:
1. Weak superposition (γ > 0): αₘ ≈ α - 1
2. Strong superposition, flat frequencies: αₘ ≈ 1
3. Strong superposition, skewed frequencies: αₘ increases with α

## 🎯 Key Results

### Weak Superposition

Loss from unlearned features:
```
L ≈ ⟨v²⟩ ∑(i>m) pᵢ
```

For power law pᵢ ∝ 1/iᵅ:
```
L ∝ m^(1-α) → αₘ = α - 1
```

### Strong Superposition

Loss from interference between representations:
```
L ∝ ∑ pᵢpⱼ (Wᵢ·Wⱼ)²
```

For isotropic vectors: (Wᵢ·Wⱼ)² ∼ 1/m → **αₘ = 1**

### LLM Connection

- Token frequencies follow Zipf's law (α ≈ 1)
- LLMs operate in strong superposition
- Observed scaling: αₘ = 0.91 ± 0.04 ≈ 1

## 💻 Usage Examples

### Basic Training

```python
from toy_model import SuperpositionToyModel, generate_data, get_feature_frequencies

# Create model
model = SuperpositionToyModel(data_dim=1000, model_dim=50)

# Generate data with power law frequencies
probs = get_feature_frequencies(1000, 'power_law', alpha=1.0)
x = generate_data(batch_size=256, data_dim=1000, feature_probs=probs)

# Forward pass
y = model(x)
loss = model.compute_loss(x, y)
```

### Custom Experiments

```python
from train_small import train_model

# Train with custom hyperparameters
results = train_model(
    data_dim=1000,
    model_dim=50,
    alpha=1.0,          # Power law exponent
    gamma=-0.5,         # Weight decay
    activation_density=1.0,
    batch_size=2048,
    total_steps=20000,
    device='cuda'
)

print(f"Final loss: {results['final_loss']:.6f}")
print(f"Fraction represented: {results['phi_half']:.4f}")
```

### Analysis

```python
from analyze import SuperpositionAnalyzer

# Load and analyze results
analyzer = SuperpositionAnalyzer('results/small_models/results_final.json')

# Compute model exponent
model_dims = np.array([10, 25, 50, 100])
losses = np.array([0.1, 0.04, 0.02, 0.01])
alpha_m, r_squared, _ = analyzer.compute_model_exponent(model_dims, losses)

print(f"Model exponent: {alpha_m:.2f}")
print(f"R²: {r_squared:.3f}")
```

## 📈 Expected Runtime

**Small models** (n=1000):
- Full sweep: ~17 hours (GPU) / ~70 hours (CPU)
- Quick test: ~30 minutes (GPU) / ~2 hours (CPU)

**Large models** (n=10240):
- Full experiments: ~8 hours (GPU) / ~40 hours (CPU)
- Quick test: ~1 hour (GPU) / ~5 hours (CPU)

**Hardware used for paper**:
- MIT computing cluster with V100 GPUs
- Parallelized across multiple cores for small model sweeps

## 🔧 Hyperparameters

### Small Models (n=1000)
- Model dimensions: [10, 15, 25, 39, 63, 100]
- Data exponents (α): 17 values from 0 to 2
- Weight decay (γ): 10 values from -1.0 to 1.0
- Batch size: 2048
- Training steps: 20,000
- Learning rate: 0.01 (cosine decay with warmup)

### Large Models (n=10240)
- Model dimensions: [8, 16, 32, 64, 128, 256, 512, 1024]
- Distributions: exponential, power_law (α=1.2), linear
- Weight decay: -1.0 (strong) and 0.1 (weak)
- Batch size: 2048
- Training steps: 20,000
- Learning rate: 0.02 × (8/m)^0.25

## 📝 Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{liu2025superposition,
  title={Superposition Yields Robust Neural Scaling},
  author={Liu, Yizhou and Liu, Ziming and Gore, Jeff},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. Areas for improvement:
- LLM analysis code (evaluating real models)
- Additional visualizations
- Optimization for faster training
- Extended theoretical analysis

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- Original paper authors: Yizhou Liu, Ziming Liu, Jeff Gore (MIT)
- Anthropic for the original toy model of superposition
- MIT Office of Research Computing for computational resources


## 🔗 Links

- 📄 [Paper (arXiv)](https://arxiv.org/abs/2404.02905)
- 📄 My article on the research paper : https://medium.com/@tarunbevara10/why-do-llms-get-smarter-as-they-get-bigger-the-hidden-geometry-of-superposition-20cc115c311c
---

**Note**: This is a reimplementation for educational and research purposes. Results may vary slightly from the paper due to randomness in initialization and data generation. For exact reproduction, use the same random seeds and hardware configuration.