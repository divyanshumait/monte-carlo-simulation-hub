# Stochastic & Monte Carlo Simulation Hub

A computational mathematics and stochastic simulation suite built in Python (`NumPy`, `Matplotlib`) exploring the **Law of Large Numbers**, **Numerical Integration Convergence**, and **Quantitative Finance Stochastic Processes**.

---

## 1. Monte Carlo Estimation of $\pi$ (`01_estimate_pi.py`)
- **Mathematical Principle:** Uniformly samples points $(x, y) \in [-1, 1]^2$ and computes the ratio falling inside the unit disk $x^2 + y^2 \le 1$, estimating $\pi \approx 4 \cdot \frac{N_{\text{inside}}}{N_{\text{total}}}$.
- **Key Observation:** Demonstrates empirical convergence toward $\pi \approx 3.14159$ as $N \to 50,000$ via the Law of Large Numbers.

![Monte Carlo Pi Estimation](01_estimate_pi.png)

---

## 2. Numerical Integration & $O(1/\sqrt{N})$ Error Convergence (`02_monte_carlo_integration.py`)
- **Mathematical Principle:** Evaluates definite integrals using random sampling across varying sample sizes ($N = 100$ to $500,000$) over 50 independent trials per sample size.
- **Key Observation:** On a log-log scale, the empirical Mean Absolute Error tracks the theoretical $O(N^{-1/2})$ convergence slope, illustrating why Monte Carlo methods overcome the curse of dimensionality.

![Monte Carlo Convergence](02_mc_convergence.png)

---

## 3. Asset Price Modeling via Geometric Brownian Motion (`03_stock_gbm_simulation.py`)
- **Mathematical Principle:** Simulates 500 equity price trajectories over 252 trading days governed by the stochastic differential equation:
  $$dS_t = \mu S_t\,dt + \sigma S_t\,dW_t$$
- **Key Observation:** Generates realistic market paths and confirms that terminal prices $S_T$ follow a **Log-Normal distribution**.

![Geometric Brownian Motion](03_stock_gbm.png)

---

## Tech Stack & How to Run
- **Language:** Python 3 (`NumPy`, `Matplotlib`)
- **Run any experiment:**
  ```bash
  pip install numpy matplotlib
  python 01_estimate_pi.py
