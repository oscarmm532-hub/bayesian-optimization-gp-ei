import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from bo_engine import run_bayesian_optimization
from objective_functions import compute_simple_regret, get_objective_config

st.set_page_config(
    page_title="Bayesian Optimization (GP + EI/UCB/PI) Lab",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 Bayesian Optimization: Gaussian Process & Acquisition Functions")
st.markdown(
    "From-scratch **Bayesian Optimization** built with **Python**, **NumPy**, **SciPy**,"
    " **Pandas**, **Matplotlib**, and **Streamlit**, pairing a **Gaussian Process** surrogate"
    " (**RBF / Matérn 5/2**) with **EI**, **UCB**, and **PI** acquisition functions against"
    " **Random Search**."
)

with st.sidebar:
  st.header("Optimization Controls")
  obj_name = st.selectbox(
      "Black-Box Objective (Maximize)",
      ["Double Peak (Deceptive)", "Multimodal Wave", "Forrester (Inverted)"],
      index=0,
  )
  kernel_type = st.selectbox("GP Kernel", ["matern52", "rbf"], index=0)
  acq_type = st.selectbox("Acquisition Function", ["EI", "UCB", "PI"], index=0)
  length_scale = st.slider("Kernel Length-Scale (ℓ)", 0.05, 0.60, 0.14, 0.01)
  n_init = st.slider("Initial Random Points", 2, 6, 3, 1)
  n_iter = st.slider("BO Iterations (Budget)", 4, 24, 12, 1)
  noise_std = st.slider("Observation Noise (σ)", 0.00, 0.20, 0.04, 0.01)
  if acq_type in ("EI", "PI"):
    xi = st.slider("Exploration Margin (ξ)", 0.00, 0.15, 0.02, 0.01)
    kappa = 2.0
  else:
    kappa = st.slider("Exploration Weight (κ)", 0.5, 4.0, 2.0, 0.1)
    xi = 0.02
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

cfg = get_objective_config(obj_name)
res = run_bayesian_optimization(
    objective_fn=cfg["fn_noisy"],
    domain=cfg["domain"],
    n_init=n_init,
    n_iter=n_iter,
    kernel_type=kernel_type,
    acq_type=acq_type,
    length_scale=length_scale,
    xi=xi,
    kappa=kappa,
    noise_std=noise_std,
    seed=int(seed),
)

regret_bo = compute_simple_regret(res["incumbents_bo"], cfg["opt_y"])
regret_rs = compute_simple_regret(res["incumbents_rs"], cfg["opt_y"])
best_bo_idx = int(np.argmax(res["y_obs"]))

m1, m2, m3, m4 = st.columns(4)
m1.metric("BO Best Value", f"{res['incumbents_bo'][-1]:.3f}", delta=f"Opt: {cfg['opt_y']:.3f}")
m2.metric("BO Final Regret", f"{regret_bo[-1]:.3f}", delta=f"{regret_bo[-1] - regret_rs[-1]:+.3f} vs Random")
m3.metric("Random Search Best", f"{res['incumbents_rs'][-1]:.3f}")
m4.metric("Total Runtime", f"{res['runtime_ms']:.2f} ms", delta=f"Next x = {res['suggested_next_x']:.3f}")

col_gp, col_reg = st.columns([1.22, 1.0])

with col_gp:
  st.subheader("1. GP Posterior Surrogate & Acquisition Function")
  fig1, (ax_top, ax_bot) = plt.subplots(
      2, 1, figsize=(6.8, 5.1), dpi=120, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
  )
  xg = res["X_grid"]
  yg_true = np.asarray(cfg["fn_clean"](xg), dtype=float)

  ax_top.plot(xg, yg_true, color="#111827", linestyle="--", linewidth=1.6, label="True Objective f(x)")
  ax_top.plot(xg, res["mu"], color="#2563eb", linewidth=2.1, label="GP Mean μ(x)")
  ax_top.fill_between(
      xg,
      res["mu"] - 2.0 * res["std"],
      res["mu"] + 2.0 * res["std"],
      color="#2563eb",
      alpha=0.18,
      label="±2σ Uncertainty",
  )
  ax_top.scatter(
      res["X_obs"][:n_init],
      res["y_obs"][:n_init],
      color="#64748b",
      s=48,
      zorder=4,
      label="Initial Samples",
  )
  ax_top.scatter(
      res["X_obs"][n_init:],
      res["y_obs"][n_init:],
      color="#dc2626",
      s=52,
      zorder=5,
      label="BO Queries",
  )
  ax_top.scatter(
      [res["X_obs"][best_bo_idx]],
      [res["y_obs"][best_bo_idx]],
      color="#10b981",
      marker="*",
      s=150,
      zorder=6,
      label="Best Found",
  )
  ax_top.set_ylabel("f(x)")
  ax_top.set_title(f"{obj_name} — {kernel_type.upper()} Kernel ({acq_type})", fontsize=10.1, fontweight="bold")
  ax_top.legend(fontsize=7.2, loc="upper left", ncol=2)
  ax_top.grid(True, linestyle="--", alpha=0.35)

  ax_bot.fill_between(xg, 0.0, res["acq"], color="#7c3aed", alpha=0.25)
  ax_bot.plot(xg, res["acq"], color="#7c3aed", linewidth=1.9, label=f"Acquisition ({acq_type})")
  ax_bot.axvline(
      res["suggested_next_x"],
      color="#10b981",
      linestyle="--",
      linewidth=1.5,
      label=f"Next x* ({res['suggested_next_x']:.2f})",
  )
  ax_bot.set_xlabel("Input x")
  ax_bot.set_ylabel(acq_type)
  ax_bot.legend(fontsize=7.4, loc="upper left")
  ax_bot.grid(True, linestyle="--", alpha=0.35)

  fig1.subplots_adjust(left=0.11, right=0.97, top=0.92, bottom=0.11, hspace=0.18)
  st.pyplot(fig1)
  plt.close(fig1)

with col_reg:
  st.subheader("2. Simple Regret Convergence (BO vs. Random)")
  fig2, ax2 = plt.subplots(figsize=(5.8, 5.1), dpi=120)
  steps = np.arange(0, n_iter + 1)
  ax2.plot(steps, regret_bo, marker="o", markersize=4.5, linewidth=2.2, color="#2563eb", label=f"Bayesian Opt ({acq_type})")
  ax2.plot(steps, regret_rs, marker="s", markersize=4.0, linewidth=2.0, linestyle="--", color="#f59e0b", label="Random Search")
  ax2.set_xlabel("BO Iteration (After Initial Points)")
  ax2.set_ylabel("Simple Regret  f(x*) − f_best")
  ax2.set_title("Sample Efficiency Comparison", fontsize=10.1, fontweight="bold")
  ax2.legend(fontsize=8.2, loc="upper right")
  ax2.grid(True, linestyle="--", alpha=0.35)
  fig2.subplots_adjust(left=0.13, right=0.96, top=0.92, bottom=0.11)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Optimization Summary")
summary_df = pd.DataFrame([
    {
        "Method": f"Bayesian Optimization ({kernel_type.upper()} + {acq_type})",
        "Total Evals": n_init + n_iter,
        "Best x": round(float(res["X_obs"][best_bo_idx]), 4),
        "Best f(x)": round(float(res["incumbents_bo"][-1]), 4),
        "Final Simple Regret": round(float(regret_bo[-1]), 4),
    },
    {
        "Method": "Random Search (Baseline)",
        "Total Evals": n_init + n_iter,
        "Best x": round(float(res["X_rs"][int(np.argmax(res["y_rs"]))]), 4),
        "Best f(x)": round(float(res["incumbents_rs"][-1]), 4),
        "Final Simple Regret": round(float(regret_rs[-1]), 4),
    },
])
st.dataframe(summary_df, use_container_width=True, hide_index=True)
