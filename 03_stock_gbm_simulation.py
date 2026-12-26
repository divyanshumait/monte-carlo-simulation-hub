import numpy as np
import matplotlib.pyplot as plt

# --- PART 1: Simulation Parameters ---
np.random.seed(42)
S0 = 100.0          # Starting stock price ($100)
mu = 0.12           # Expected annual return (12%)
sigma = 0.25        # Annual volatility / risk (25%)
T = 1.0             # Time horizon (1 year)
days = 252          # Trading days in a year
dt = T / days       # Time step per day
num_paths = 500     # Number of possible future scenarios to simulate

# --- PART 2: Core Geometric Brownian Motion Logic (Only 4 lines of math!) ---
# 1. Generate random daily shocks Z ~ Normal(0, 1) for all paths and days
Z = np.random.normal(0, 1, (num_paths, days))

# 2. Calculate daily growth multipliers using the exact GBM formula
daily_returns = np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)

# 3. Multiply the daily changes cumulatively starting from S0 = $100
price_paths = np.zeros((num_paths, days + 1))
price_paths[:, 0] = S0
price_paths[:, 1:] = S0 * np.cumprod(daily_returns, axis=1)

final_prices = price_paths[:, -1]
print(f"Starting Price: ${S0:.2f}")
print(f"Average Final Price after 1 Year: ${np.mean(final_prices):.2f}")
print(f"Probability of Ending Above $100: {np.mean(final_prices > 100) * 100:.1f}%")

# --- PART 3: Plotting Boilerplate (Trajectories + Final Distribution) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Left plot: First 40 simulated 1-year stock trajectories
time_axis = np.arange(days + 1)
for i in range(40):
    ax1.plot(time_axis, price_paths[i], linewidth=1, alpha=0.7)
ax1.plot(time_axis, np.mean(price_paths, axis=0), color='black', linewidth=2.5, label='Mean Path (500 Sims)')
ax1.axhline(S0, color='gray', linestyle='--', linewidth=1)
ax1.set_xlabel('Trading Days (1 Year)')
ax1.set_ylabel('Stock Price ($)')
ax1.set_title('Geometric Brownian Motion: 40 Simulated Stock Paths')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Right plot: Histogram of all 500 final stock prices at Day 252
ax2.hist(final_prices, bins=30, color='#2b8cbe', edgecolor='black', alpha=0.8)
ax2.axvline(np.mean(final_prices), color='red', linestyle='--', linewidth=2, label=f'Mean: ${np.mean(final_prices):.2f}')
ax2.axvline(S0, color='black', linestyle=':', linewidth=1.5, label='Initial Price ($100)')
ax2.set_xlabel('Final Stock Price at Day 252 ($)')
ax2.set_ylabel('Frequency (Out of 500 Simulations)')
ax2.set_title('Terminal Stock Price Distribution (Log-Normal)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('images/03_stock_gbm.png', dpi=300)
plt.show()
