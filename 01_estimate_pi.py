import numpy as np
import matplotlib.pyplot as plt

# 1. Generate 50,000 random (x, y) dart throws in [-1, 1] x [-1, 1]
np.random.seed(42)
num_darts = 50000
x = np.random.uniform(-1, 1, num_darts)
y = np.random.uniform(-1, 1, num_darts)

# 2. Check which darts land inside the unit circle (x^2 + y^2 <= 1)
inside_circle = (x**2 + y**2) <= 1

# 3. Track running estimate of pi as darts accumulate
cumulative_inside = np.cumsum(inside_circle)
dart_counts = np.arange(1, num_darts + 1)
pi_estimates = 4 * cumulative_inside / dart_counts

print(f"Final Monte Carlo Estimate of Pi after {num_darts} darts: {pi_estimates[-1]:.6f}")
print(f"Actual Pi: {np.pi:.6f} | Error: {abs(pi_estimates[-1] - np.pi):.6f}")

# 4. Plot both the dartboard and the convergence graph
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left plot: First 3,000 darts on the board
sample = 3000
ax1.scatter(x[:sample][inside_circle[:sample]], y[:sample][inside_circle[:sample]], color='#2b8cbe', s=2, label='Inside Circle')
ax1.scatter(x[:sample][~inside_circle[:sample]], y[:sample][~inside_circle[:sample]], color='#e34a33', s=2, label='Outside Circle')
theta = np.linspace(0, 2 * np.pi, 300)
ax1.plot(np.cos(theta), np.sin(theta), color='black', linewidth=1.5)
ax1.set_aspect('equal')
ax1.set_title('Monte Carlo Dartboard (First 3,000 Darts)')
ax1.legend(loc='upper right')

# Right plot: Convergence of Pi estimate (Law of Large Numbers)
ax2.plot(dart_counts, pi_estimates, color='#2b8cbe', linewidth=1.2, label='Running Estimate')
ax2.axhline(np.pi, color='black', linestyle='--', linewidth=1.5, label='True π (3.14159...)')
ax2.set_xscale('log')
ax2.set_ylim(2.8, 3.5)
ax2.set_xlabel('Number of Darts (Log Scale)')
ax2.set_ylabel('Estimated Value of π')
ax2.set_title('Convergence to π (Law of Large Numbers)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('images/01_estimate_pi.png', dpi=300)
plt.show()
