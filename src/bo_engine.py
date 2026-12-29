import time
import numpy as np
from scipy.stats import norm


def kernel_matrix(
    X1: np.ndarray,
    X2: np.ndarray,
    kernel_type: str = "matern52",
    length_scale: float = 0.25,
    signal_var: float = 1.0,
) -> np.ndarray:
  """Calcula la matriz de covarianza RBF o Matérn 5/2 entre conjuntos 1D/2D."""
  X1 = np.atleast_2d(X1)
  X2 = np.atleast_2d(X2)
  dists = np.abs(X1 - X2.T) / max(length_scale, 1e-6)

  if kernel_type == "rbf":
    return signal_var * np.exp(-0.5 * dists**2)

  # Matérn 5/2
  sqrt5_d = np.sqrt(5.0) * dists
  return signal_var * (1.0 + sqrt5_d + (5.0 / 3.0) * dists**2) * np.exp(-sqrt5_d)


def gp_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_grid: np.ndarray,
    kernel_type: str = "matern52",
    length_scale: float = 0.25,
    signal_var: float = 1.0,
    noise_std: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
  """Inferencia posterior exacta de Proceso Gaussiano (media y desviación estándar)."""
  X_tr = X_train.reshape(-1, 1)
  X_te = X_grid.reshape(-1, 1)

  # Estandarizar y para estabilidad de la escala de señal
  y_mean = float(np.mean(y_train))
  y_centered = y_train - y_mean

  K = kernel_matrix(X_tr, X_tr, kernel_type, length_scale, signal_var)
  K += (noise_std**2 + 1e-6) * np.eye(len(X_tr))
  K_s = kernel_matrix(X_tr, X_te, kernel_type, length_scale, signal_var)
  K_ss = kernel_matrix(X_te, X_te, kernel_type, length_scale, signal_var)

  try:
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_centered))
    v = np.linalg.solve(L, K_s)
    mu = y_mean + K_s.T @ alpha
    var = np.diag(K_ss) - np.sum(v**2, axis=0)
  except np.linalg.LinAlgError:
    K_inv = np.linalg.pinv(K)
    mu = y_mean + K_s.T @ (K_inv @ y_centered)
    var = np.diag(K_ss - K_s.T @ K_inv @ K_s)

  std = np.sqrt(np.maximum(var, 1e-10))
  return mu, std


def compute_acquisition(
    mu: np.ndarray,
    std: np.ndarray,
    y_best: float,
    acq_type: str = "EI",
    xi: float = 0.02,
    kappa: float = 2.0,
) -> np.ndarray:
  """Calcula la función de adquisición (EI, UCB o PI) para maximización."""
  std_safe = np.maximum(std, 1e-9)

  if acq_type == "UCB":
    return mu + kappa * std

  improvement = mu - y_best - xi
  z = improvement / std_safe

  if acq_type == "PI":
    return norm.cdf(z)

  # Expected Improvement (EI)
  ei = improvement * norm.cdf(z) + std_safe * norm.pdf(z)
  return np.where(std > 1e-9, np.maximum(ei, 0.0), 0.0)


def run_bayesian_optimization(
    objective_fn,
    domain: tuple[float, float],
    n_init: int = 3,
    n_iter: int = 12,
    kernel_type: str = "matern52",
    acq_type: str = "EI",
    length_scale: float = 0.25,
    xi: float = 0.02,
    kappa: float = 2.0,
    noise_std: float = 0.05,
    seed: int = 42,
    n_grid: int = 300,
) -> dict:
  """Ejecuta Optimización Bayesiana secuencial y compara contra Random Search."""
  t0 = time.perf_counter()
  rng = np.random.default_rng(seed)
  low, high = domain
  X_grid = np.linspace(low, high, n_grid)

  # Puntos iniciales compartidos para una comparación justa
  X_init = rng.uniform(low, high, size=n_init)
  y_init = np.array([objective_fn(float(x), rng, noise_std) for x in X_init], dtype=float)

  X_obs = X_init.copy()
  y_obs = y_init.copy()
  incumbents_bo = [float(np.max(y_obs))]

  last_mu = np.zeros_like(X_grid)
  last_std = np.ones_like(X_grid)
  last_acq = np.zeros_like(X_grid)
  next_x = float(X_grid[0])

  for _ in range(n_iter):
    mu, std = gp_predict(
        X_obs,
        y_obs,
        X_grid,
        kernel_type=kernel_type,
        length_scale=length_scale,
        signal_var=1.0,
        noise_std=max(noise_std, 1e-3),
    )
    y_best = float(np.max(y_obs))
    acq = compute_acquisition(mu, std, y_best=y_best, acq_type=acq_type, xi=xi, kappa=kappa)

    # Evitar repetir exactamente el mismo punto si hay meseta numérica
    best_idx = int(np.argmax(acq))
    next_x = float(X_grid[best_idx])
    if np.min(np.abs(X_obs - next_x)) < 1e-4:
      next_x = float(rng.uniform(low, high))

    next_y = objective_fn(next_x, rng, noise_std)
    X_obs = np.append(X_obs, next_x)
    y_obs = np.append(y_obs, next_y)
    incumbents_bo.append(float(np.max(y_obs)))

    last_mu = mu
    last_std = std
    last_acq = acq

  # Baseline: Random Search con el mismo presupuesto total
  rng_rs = np.random.default_rng(seed + 101)
  X_rs = np.concatenate([X_init, rng_rs.uniform(low, high, size=n_iter)])
  y_rs = np.concatenate([
      y_init,
      np.array([objective_fn(float(x), rng_rs, noise_std) for x in X_rs[n_init:]], dtype=float),
  ])
  incumbents_rs = [float(np.max(y_rs[: n_init + k])) for k in range(n_iter + 1)]

  # Recalcular GP final incluyendo la última observación
  final_mu, final_std = gp_predict(
      X_obs,
      y_obs,
      X_grid,
      kernel_type=kernel_type,
      length_scale=length_scale,
      signal_var=1.0,
      noise_std=max(noise_std, 1e-3),
  )
  final_acq = compute_acquisition(
      final_mu,
      final_std,
      y_best=float(np.max(y_obs)),
      acq_type=acq_type,
      xi=xi,
      kappa=kappa,
  )
  suggested_next_x = float(X_grid[int(np.argmax(final_acq))])

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  return {
      "X_grid": X_grid,
      "X_obs": X_obs,
      "y_obs": y_obs,
      "X_rs": X_rs,
      "y_rs": y_rs,
      "mu": final_mu,
      "std": final_std,
      "acq": final_acq,
      "suggested_next_x": suggested_next_x,
      "incumbents_bo": np.array(incumbents_bo, dtype=float),
      "incumbents_rs": np.array(incumbents_rs, dtype=float),
      "last_mu": last_mu,
      "last_std": last_std,
      "last_acq": last_acq,
      "runtime_ms": float(elapsed_ms),
  }
