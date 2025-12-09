"""
Bayesian Inference Example
Demonstrates updating beliefs with data using Bayes' theorem
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def bayesian_coin_flip(prior_alpha, prior_beta, data, num_flips=100):
    """
    Bayesian inference for coin flip probability
    
    Parameters:
    -----------
    prior_alpha : float
        Alpha parameter of Beta prior
    prior_beta : float
        Beta parameter of Beta prior
    data : array
        Observed coin flips (1 = heads, 0 = tails)
    num_flips : int
        Number of flips to simulate
    
    Returns:
    --------
    posterior_alpha : float
        Alpha parameter of Beta posterior
    posterior_beta : float
        Beta parameter of Beta posterior
    """
    # Count successes (heads)
    num_heads = np.sum(data)
    num_tails = len(data) - num_heads
    
    # Update parameters (Beta-Binomial conjugate pair)
    posterior_alpha = prior_alpha + num_heads
    posterior_beta = prior_beta + num_tails
    
    return posterior_alpha, posterior_beta

def plot_bayesian_update(prior_alpha, prior_beta, data, title="Bayesian Coin Flip"):
    """Visualize prior, likelihood, and posterior"""
    theta = np.linspace(0, 1, 1000)
    
    # Prior
    prior = stats.beta(prior_alpha, prior_beta)
    prior_pdf = prior.pdf(theta)
    
    # Likelihood (binomial)
    num_heads = np.sum(data)
    num_tails = len(data) - num_heads
    likelihood = stats.binom.pmf(num_heads, len(data), theta)
    likelihood = likelihood / np.max(likelihood)  # Normalize for visualization
    
    # Posterior
    posterior_alpha, posterior_beta = bayesian_coin_flip(
        prior_alpha, prior_beta, data
    )
    posterior = stats.beta(posterior_alpha, posterior_beta)
    posterior_pdf = posterior.pdf(theta)
    
    # Plot
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(theta, prior_pdf, 'b-', linewidth=2, label=f'Prior: Beta({prior_alpha}, {prior_beta})')
    plt.plot(theta, likelihood, 'g--', linewidth=2, label=f'Likelihood: {num_heads}H, {num_tails}T')
    plt.plot(theta, posterior_pdf, 'r-', linewidth=2, label=f'Posterior: Beta({posterior_alpha}, {posterior_beta})')
    plt.xlabel('Probability of Heads (θ)')
    plt.ylabel('Density')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Show statistics
    plt.subplot(2, 1, 2)
    prior_mean = prior_alpha / (prior_alpha + prior_beta)
    posterior_mean = posterior_alpha / (posterior_alpha + posterior_beta)
    
    stats_text = f"""
    Prior Mean: {prior_mean:.3f}
    Posterior Mean: {posterior_mean:.3f}
    MLE Estimate: {num_heads/len(data):.3f}
    Data: {num_heads} heads, {num_tails} tails
    """
    plt.text(0.5, 0.5, stats_text, fontsize=12, 
             verticalalignment='center', horizontalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return posterior_alpha, posterior_beta

def bayesian_linear_regression(X, y, prior_precision=1.0, noise_precision=1.0):
    """
    Bayesian linear regression
    
    Parameters:
    -----------
    X : array (n_samples, n_features)
        Input features
    y : array (n_samples,)
        Target values
    prior_precision : float
        Precision (inverse variance) of prior on weights
    noise_precision : float
        Precision of noise
    
    Returns:
    --------
    posterior_mean : array
        Mean of posterior weight distribution
    posterior_cov : array
        Covariance of posterior weight distribution
    """
    n_samples, n_features = X.shape
    
    # Prior: w ~ N(0, (1/prior_precision) * I)
    prior_cov = np.eye(n_features) / prior_precision
    
    # Posterior: w|X,y ~ N(μ, Σ)
    # Σ = (prior_precision * I + noise_precision * X^T X)^(-1)
    # μ = Σ * noise_precision * X^T y
    
    posterior_cov = np.linalg.inv(
        prior_precision * np.eye(n_features) + 
        noise_precision * X.T @ X
    )
    posterior_mean = posterior_cov @ (noise_precision * X.T @ y)
    
    return posterior_mean, posterior_cov

if __name__ == "__main__":
    print("=" * 60)
    print("Bayesian Inference Examples")
    print("=" * 60)
    
    # Example 1: Coin flip with uniform prior
    print("\n1. Coin Flip: Uniform Prior (Beta(1, 1))")
    print("-" * 60)
    np.random.seed(42)
    true_prob = 0.7
    data = np.random.binomial(1, true_prob, size=20)
    
    prior_alpha, prior_beta = 1, 1  # Uniform prior
    posterior_alpha, posterior_beta = bayesian_coin_flip(
        prior_alpha, prior_beta, data
    )
    
    print(f"Data: {np.sum(data)} heads, {len(data) - np.sum(data)} tails")
    print(f"Prior: Beta({prior_alpha}, {prior_beta})")
    print(f"Posterior: Beta({posterior_alpha}, {posterior_beta})")
    print(f"Prior mean: {prior_alpha/(prior_alpha+prior_beta):.3f}")
    print(f"Posterior mean: {posterior_alpha/(posterior_alpha+posterior_beta):.3f}")
    print(f"MLE estimate: {np.mean(data):.3f}")
    print(f"True probability: {true_prob:.3f}")
    
    # Example 2: Coin flip with informative prior
    print("\n2. Coin Flip: Informative Prior (Beta(5, 5))")
    print("-" * 60)
    prior_alpha, prior_beta = 5, 5  # Prior centered at 0.5
    posterior_alpha, posterior_beta = bayesian_coin_flip(
        prior_alpha, prior_beta, data
    )
    
    print(f"Data: {np.sum(data)} heads, {len(data) - np.sum(data)} tails")
    print(f"Prior: Beta({prior_alpha}, {prior_beta})")
    print(f"Posterior: Beta({posterior_alpha}, {posterior_beta})")
    print(f"Prior mean: {prior_alpha/(prior_alpha+prior_beta):.3f}")
    print(f"Posterior mean: {posterior_alpha/(posterior_alpha+posterior_beta):.3f}")
    
    # Example 3: Bayesian linear regression
    print("\n3. Bayesian Linear Regression")
    print("-" * 60)
    np.random.seed(42)
    n_samples = 50
    X = np.random.randn(n_samples, 2)
    true_weights = np.array([2.0, -1.0])
    y = X @ true_weights + np.random.randn(n_samples) * 0.5
    
    posterior_mean, posterior_cov = bayesian_linear_regression(X, y)
    
    print(f"True weights: {true_weights}")
    print(f"Posterior mean: {posterior_mean}")
    print(f"Posterior std: {np.sqrt(np.diag(posterior_cov))}")
    
    # Visualize (uncomment to see plots)
    # plot_bayesian_update(1, 1, data, "Bayesian Coin Flip: Uniform Prior")
    
    print("\n" + "=" * 60)
    print("Key Concepts Demonstrated:")
    print("- Prior represents initial belief")
    print("- Likelihood represents observed data")
    print("- Posterior combines prior and likelihood")
    print("- More data → posterior closer to MLE")
    print("- Stronger prior → posterior closer to prior")
    print("=" * 60)

