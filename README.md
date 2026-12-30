# Bayesian Optimization: Gaussian Process & Acquisition Functions

A from-scratch **Bayesian Optimization** workstation built with **Python**, **NumPy**, **SciPy**, **Pandas**, **Matplotlib**, and **Streamlit**, pairing a **Gaussian Process (GP)** surrogate (**RBF / Matérn 5/2**) with **Expected Improvement (EI)**, **Upper Confidence Bound (UCB)**, and **Probability of Improvement (PI)** acquisition functions benchmarked directly against **Random Search**.

🚀 **Live Demo:** [Try the Bayesian Optimization Lab Here](https://oscar-bayesian-optimization-gp.streamlit.app/)

## Modular Bayesian Optimization Architecture
```mermaid
flowchart LR
    A["Black-Box Objective<br/>Initial Samples (X₀, y₀)"] --> B["Gaussian Process Surrogate<br/>RBF / Matérn 5/2 • Cholesky"]
    B --> C["Acquisition Function<br/>EI • UCB • PI"]
    C --> D["Next Query Selection (x*)<br/>Exploration–Exploitation Balance"]
    D --> E["Simple Regret Tracking<br/>BO vs. Random Search"]
```

## Project Structure
* `src/bo_engine.py` — Implements **RBF** and **Matérn 5/2** covariance kernels, exact **Gaussian Process** posterior inference (Cholesky with pseudoinverse fallback), **EI / UCB / PI** acquisition functions, and the sequential BO loop benchmarked against **Random Search**.
* `src/objective_functions.py` — Defines noisy 1D multimodal maximization benchmarks (`Double Peak (Deceptive)`, `Multimodal Wave`, and `Forrester (Inverted)`) and computes cumulative **simple regret**.
* `app.py` — Interactive Streamlit workstation with controls for objective function, kernel type, acquisition function, length-scale ($\ell$), exploration margin/weight ($\xi$ or $\kappa$), iteration budget, and observation noise ($\sigma$), plotting the GP posterior ($\mu \pm 2\sigma$), acquisition curve, and simple regret comparison.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Fair Baseline Comparison:** Shares identical initial observations and total evaluation budgets between **Bayesian Optimization** and **Random Search** to isolate sample efficiency gains.
* **Flexible Exploration–Exploitation Control:** Switches seamlessly between **EI**, **UCB**, and **PI** with live tuning of $\xi$ or $\kappa$ alongside kernel length-scale ($\ell$).
* **Numerical Robustness:** Uses centered target values, jitter-regularized Cholesky decomposition, and pseudoinverse fallback to keep posterior variance estimates stable across low-noise regimes.
<img width="941" height="413" alt="image" src="https://github.com/user-attachments/assets/3664b603-909c-4254-b686-7ad077cea3ad" />
