import numpy as np


def get_objective_config(name: str) -> dict:
  """Devuelve la función objetivo 1D (maximización), su dominio y óptimo global aproximado."""
  if name == "Forrester (Inverted)":
    def fn_clean(x: np.ndarray | float) -> np.ndarray | float:
      return -((6.0 * x - 2.0) ** 2) * np.sin(12.0 * x - 4.0) / 10.0

    domain = (0.0, 1.0)
  elif name == "Multimodal Wave":
    def fn_clean(x: np.ndarray | float) -> np.ndarray | float:
      return np.sin(3.5 * np.pi * x) * (1.0 - 0.5 * x) + 0.65 * np.cos(1.5 * np.pi * x)

    domain = (0.0, 2.0)
  else:  # "Double Peak (Deceptive)"
    def fn_clean(x: np.ndarray | float) -> np.ndarray | float:
      peak1 = 1.05 * np.exp(-((x - 0.25) ** 2) / (2.0 * 0.11**2))
      peak2 = 1.55 * np.exp(-((x - 0.78) ** 2) / (2.0 * 0.06**2))
      ripple = 0.12 * np.sin(14.0 * x)
      return peak1 + peak2 + ripple

    domain = (0.0, 1.0)

  grid = np.linspace(domain[0], domain[1], 2000)
  y_true = np.asarray(fn_clean(grid), dtype=float)
  opt_idx = int(np.argmax(y_true))

  def fn_noisy(x: float, rng: np.random.Generator, noise_std: float) -> float:
    return float(fn_clean(x) + rng.normal(0.0, noise_std))

  return {
      "name": name,
      "fn_clean": fn_clean,
      "fn_noisy": fn_noisy,
      "domain": domain,
      "opt_x": float(grid[opt_idx]),
      "opt_y": float(y_true[opt_idx]),
  }


def compute_simple_regret(incumbents: np.ndarray, opt_y: float) -> np.ndarray:
  """Regret simple acumulado: f(x*) - max_{t<=T} f(x_t)."""
  return np.maximum(opt_y - incumbents, 0.0)
