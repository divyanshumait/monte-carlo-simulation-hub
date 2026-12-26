import numpy as np
import matplotlib.pyplot as plt
from math import erf

# True value of integral of e^(-x^2) from 0 to 1 using the error function
true_value = 0.5 * np.sqrt(np.pi) * erf(1)

# --- PART 1: Core Monte Carlo Integration (Only 3 lines of math!) ---
np.random.seed(42)
N = 100000
x = np.random.uniform(0, 1, N)          # 1. Pick random x in [0, 1]
f_x = np.exp(-x**2)                     # 2. Evaluate f(x) = e^(-x^2)
mc_estimate = np.mean(f_x)              # 3. Average height * width (1 - 0)

print(f"Monte Carlo Estimate (N={N}): {mc_estimate:.6f}")
print(f"Exact Analytical Value:        {true_value:.6f}")

# --- PART 2: Verify O(1/sqrt(N)) Error Convergence ---
sample_sizes = [100, 500, 1000, 5000, 10000, 50000, 100000, 500000]
mean_errors = []

for n in sample_sizes:
    # Run 50 independent trials for each sample size to get average error
    trials = np.random.uniform(0, 1, (50, n))
    estimates = np.mean(np.exp(-trials**2), axis=1)
    mean_errors.append(np.mean(np.abs(estimates - true_value)))

# --- PART 3: Plotting Boilerplate ---
plt.figure(figsize=(8, 5))
plt.loglog(sample_sizes, mean_errors, 'o-', color='#2b8cbe', linewidth=2, label='Empirical Monte Carlo Error')

# Reference slope line: C / sqrt(N)
ref_line = mean_errors[0] * np.sqrt(sample_sizes[0]) / np.sqrt(sample_sizes)
plt.loglog(sample_sizes, ref_line, '--', color='black', linewidth=1.5, label='Theoretical $O(1/\\sqrt{N})$ Rate')

plt.xlabel('Number of Samples (N) [Log Scale]')
plt.ylabel('Mean Absolute Error [Log Scale]')
plt.title('Monte Carlo Integration Convergence: $\\int_0^1 e^{-x^2} dx$')
plt.legend()
plt.grid(True, which='both', alpha=0.3)
plt.tight_layout()
plt.savefig('images/02_mc_convergence.png', dpi=300)
plt.show()
