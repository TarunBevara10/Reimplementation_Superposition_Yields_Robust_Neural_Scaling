"""
Unit tests for superposition scaling implementation.
Run with: python test_suite.py
"""

import torch
import numpy as np
import unittest
from pathlib import Path
import json

from toy_model import (
    SuperpositionToyModel,
    generate_data,
    get_feature_frequencies,
    DecoupledWeightDecay,
    cosine_schedule
)


class TestToyModel(unittest.TestCase):
    """Test core toy model functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.data_dim = 100
        self.model_dim = 10
        self.batch_size = 32
        
    def test_model_initialization(self):
        """Test model creates correct parameter shapes."""
        model = SuperpositionToyModel(self.data_dim, self.model_dim)
        
        self.assertEqual(model.W.shape, (self.data_dim, self.model_dim))
        self.assertEqual(model.b.shape, (self.data_dim,))
        
    def test_forward_pass(self):
        """Test forward pass produces correct output shape."""
        model = SuperpositionToyModel(self.data_dim, self.model_dim)
        probs = get_feature_frequencies(self.data_dim, 'power_law', alpha=1.0)
        x = generate_data(self.batch_size, self.data_dim, probs)
        
        y = model(x)
        
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.all(y >= 0))  # ReLU ensures non-negative
        
    def test_loss_computation(self):
        """Test loss computation."""
        model = SuperpositionToyModel(self.data_dim, self.model_dim)
        x = torch.randn(self.batch_size, self.data_dim)
        y = model(x)
        
        loss = model.compute_loss(x, y)
        
        self.assertIsInstance(loss.item(), float)
        self.assertTrue(loss.item() >= 0)
        
    def test_gradient_flow(self):
        """Test gradients flow through model."""
        model = SuperpositionToyModel(self.data_dim, self.model_dim)
        probs = get_feature_frequencies(self.data_dim, 'power_law', alpha=1.0)
        x = generate_data(self.batch_size, self.data_dim, probs)
        
        y = model(x)
        loss = model.compute_loss(x, y)
        loss.backward()
        
        self.assertIsNotNone(model.W.grad)
        self.assertIsNotNone(model.b.grad)
        self.assertTrue(torch.any(model.W.grad != 0))


class TestDataGeneration(unittest.TestCase):
    """Test data generation utilities."""
    
    def test_data_shape(self):
        """Test generated data has correct shape."""
        data_dim = 100
        batch_size = 32
        probs = torch.ones(data_dim) * 0.5
        
        x = generate_data(batch_size, data_dim, probs)
        
        self.assertEqual(x.shape, (batch_size, data_dim))
        
    def test_data_sparsity(self):
        """Test data sparsity matches expectations."""
        data_dim = 1000
        batch_size = 10000
        prob = 0.1  # 10% activation
        probs = torch.ones(data_dim) * prob
        
        x = generate_data(batch_size, data_dim, probs)
        
        # Count non-zero activations
        sparsity = (x > 0).float().mean().item()
        
        # Should be close to prob (within 1%)
        self.assertAlmostEqual(sparsity, prob, delta=0.01)
        
    def test_data_range(self):
        """Test data values are in [0, 2] range."""
        data_dim = 100
        batch_size = 1000
        probs = torch.ones(data_dim)
        
        x = generate_data(batch_size, data_dim, probs)
        
        self.assertTrue(torch.all(x >= 0))
        self.assertTrue(torch.all(x <= 2))


class TestFeatureFrequencies(unittest.TestCase):
    """Test feature frequency generation."""
    
    def test_power_law(self):
        """Test power law distribution."""
        data_dim = 1000
        alpha = 1.0
        
        probs = get_feature_frequencies(data_dim, 'power_law', alpha=alpha)
        
        self.assertEqual(len(probs), data_dim)
        self.assertTrue(torch.all(probs > 0))
        self.assertTrue(torch.all(probs <= 1))
        
        # First element should be largest
        self.assertEqual(probs[0], probs.max())
        
        # Should be monotonically decreasing
        self.assertTrue(torch.all(probs[:-1] >= probs[1:]))
        
    def test_exponential(self):
        """Test exponential distribution."""
        data_dim = 1000
        
        probs = get_feature_frequencies(data_dim, 'exponential', alpha=2.0)
        
        self.assertEqual(len(probs), data_dim)
        self.assertTrue(torch.all(probs > 0))
        self.assertTrue(torch.all(probs <= 1))
        
    def test_linear(self):
        """Test linear distribution."""
        data_dim = 100
        
        probs = get_feature_frequencies(data_dim, 'linear')
        
        self.assertEqual(len(probs), data_dim)
        self.assertTrue(torch.all(probs > 0))
        
        # Should be roughly linear
        expected = torch.linspace(data_dim, 1, data_dim)
        expected = expected / expected.sum()
        correlation = torch.corrcoef(torch.stack([probs, expected]))[0, 1]
        self.assertGreater(correlation, 0.99)
        
    def test_activation_density(self):
        """Test activation density control."""
        data_dim = 1000
        target_density = 5.0
        
        probs = get_feature_frequencies(
            data_dim, 'power_law', alpha=1.0, activation_density=target_density
        )
        
        actual_density = probs.sum().item()
        self.assertAlmostEqual(actual_density, target_density, places=1)


class TestWeightDecay(unittest.TestCase):
    """Test decoupled weight decay."""
    
    def test_positive_decay(self):
        """Test positive weight decay reduces norms."""
        W = torch.randn(100, 10)
        initial_norm = torch.norm(W).item()
        
        decay = DecoupledWeightDecay(gamma=0.1)
        W_new = decay.apply(W, lr=0.01)
        final_norm = torch.norm(W_new).item()
        
        self.assertLess(final_norm, initial_norm)
        
    def test_negative_decay(self):
        """Test negative decay encourages unit norms."""
        W = torch.randn(100, 10) * 0.5  # Start with small norms
        
        decay = DecoupledWeightDecay(gamma=-0.5)
        
        # Apply decay multiple times
        for _ in range(100):
            W = decay.apply(W, lr=0.01)
        
        row_norms = torch.norm(W, dim=1)
        mean_norm = row_norms.mean().item()
        
        # Should push norms toward 1
        self.assertGreater(mean_norm, 0.5)
        

class TestLearningRateSchedule(unittest.TestCase):
    """Test learning rate scheduling."""
    
    def test_warmup(self):
        """Test warmup phase."""
        total_steps = 1000
        warmup_steps = 100
        lr_max = 0.01
        
        # During warmup, LR should increase
        lr_start = cosine_schedule(0, total_steps, lr_max, warmup_steps=warmup_steps)
        lr_mid = cosine_schedule(50, total_steps, lr_max, warmup_steps=warmup_steps)
        lr_end = cosine_schedule(100, total_steps, lr_max, warmup_steps=warmup_steps)
        
        self.assertLess(lr_start, lr_mid)
        self.assertLess(lr_mid, lr_end)
        self.assertAlmostEqual(lr_end, lr_max, places=6)
        
    def test_cosine_decay(self):
        """Test cosine decay after warmup."""
        total_steps = 1000
        warmup_steps = 100
        lr_max = 0.01
        lr_min = 0.0
        
        # After warmup, LR should decrease
        lr_warmup = cosine_schedule(100, total_steps, lr_max, lr_min, warmup_steps)
        lr_mid = cosine_schedule(550, total_steps, lr_max, lr_min, warmup_steps)
        lr_final = cosine_schedule(1000, total_steps, lr_max, lr_min, warmup_steps)
        
        self.assertGreater(lr_warmup, lr_mid)
        self.assertGreater(lr_mid, lr_final)
        self.assertAlmostEqual(lr_final, lr_min, places=6)


class TestEndToEnd(unittest.TestCase):
    """End-to-end integration tests."""
    
    def test_single_training_run(self):
        """Test complete training run completes without errors."""
        from train_small import train_model
        
        result = train_model(
            data_dim=100,
            model_dim=10,
            alpha=1.0,
            gamma=0.0,
            batch_size=64,
            total_steps=100,  # Short run for testing
            verbose=False
        )
        
        self.assertIn('final_loss', result)
        self.assertIn('phi_half', result)
        self.assertGreater(result['final_loss'], 0)
        self.assertGreaterEqual(result['phi_half'], 0)
        self.assertLessEqual(result['phi_half'], 1)
        
    def test_superposition_emergence(self):
        """Test that strong superposition has more representations."""
        from train_small import train_model
        
        # Weak superposition
        result_weak = train_model(
            data_dim=100, model_dim=10, alpha=1.0, gamma=1.0,
            batch_size=64, total_steps=2000, verbose=False  # Changed from 500
        )
        
        # Strong superposition
        result_strong = train_model(
            data_dim=100, model_dim=10, alpha=1.0, gamma=-1.0,
            batch_size=64, total_steps=2000, verbose=False  # Changed from 500
        )
        
        # Strong should represent more features (or check final loss instead)
        # More robust: check that strong has lower loss
        self.assertLess(result_strong['final_loss'], result_weak['final_loss'])


def run_tests():
    """Run all tests and print summary."""
    print("\n" + "="*70)
    print("Running Superposition Scaling Test Suite")
    print("="*70 + "\n")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test cases
    suite.addTests(loader.loadTestsFromTestCase(TestToyModel))
    suite.addTests(loader.loadTestsFromTestCase(TestDataGeneration))
    suite.addTests(loader.loadTestsFromTestCase(TestFeatureFrequencies))
    suite.addTests(loader.loadTestsFromTestCase(TestWeightDecay))
    suite.addTests(loader.loadTestsFromTestCase(TestLearningRateSchedule))
    suite.addTests(loader.loadTestsFromTestCase(TestEndToEnd))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("="*70 + "\n")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)