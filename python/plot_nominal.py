"""
==============================================================================
PLOT_NOMINAL.PY - High-Resolution Publication Vector Renderer (Figure 2)

Manuscript:
  "Autonomous Neural Adaptive Control as a Self-Consistent Transfer Operator:
   A Barycentric State-Parameter Formulation" (Section 8.2, Figure 2)

Authors:
  Stefano Galatolo (Universita di Pisa, stefano.galatolo@unipi.it)
  Vittorio Lippi (Calejo Hybrid Intelligence AB, vittorio.lippi@calejo.ai)

Publication & License:
  - Target Venue:     Journal of Nonlinear Science (submitted, 2026)
  - License:          MIT License (c) 2026 Stefano Galatolo and Vittorio Lippi

Subject Classification & Keywords:
  AMS MSC (2020): 37C30, 93C40, 37M25, 62L20
  Keywords: Self-Consistent Transfer Operator (STO), Nominal Convergence,
            Proposition 7.7 Regularization Shift O(lambda), Drift Return Map,
            Reflected Noisy Cubic Control System.

Scientific Questions Visualized:
  - Left Panel: How does the parameter error ||theta_n - theta_opt||_2 decay
    across regularization levels lambda in {0, 1e-6, 1e-3} compared to the
    convergence toward the displaced regularized equilibrium theta_*^lambda?
  - Right Panel: Does the learned polynomial compensator cancel the cubic
    nonlinearity 0.15 x^3 and recover the linear target drift 0.80 x?

Input Data Dependencies (relative to the repository root):
  - data/data_part1_nominal.mat
  - data/data_fast_theorem74.mat

Output Artifact:
  - figures/fig_part1_nominal_convergence.pdf
==============================================================================
"""

import numpy as np
import scipy.io as sio
from pathlib import Path
import matplotlib.pyplot as plt

# Repository folders (independent of the current working directory)
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / 'data'
FIG_DIR = REPO_ROOT / 'figures'
SUPP_DIR = FIG_DIR / 'supplementary'
FIG_DIR.mkdir(exist_ok=True)
SUPP_DIR.mkdir(exist_ok=True)

def generate_nominal_figure():
    d_nom = sio.loadmat(str(DATA_DIR / 'data_part1_nominal.mat'))
    d_fast = sio.loadmat(str(DATA_DIR / 'data_fast_theorem74.mat'))
    
    E_pe = d_nom['E_pe'] # 3 x 40000
    theta_final_pe = d_nom['theta_final_pe']
    
    # Q1: How does ||theta_n - theta_*^lambda||_2 behave?
    # E_reg_fast in data_fast_theorem74.mat is integrated for 25,000 steps,
    # whereas the runs in data_part1_nominal.mat span 40,000 steps.
    # Truncate all left-panel trajectories to the common 25,000-step horizon
    # (all curves reach their stationary floor / bias plateau before ~13,000 steps).
    E_reg_fast = d_fast['E_reg_fast'].flatten()
    N_plot = min(E_pe.shape[1], len(E_reg_fast))
    steps = np.arange(1, N_plot + 1)
    E_reg_pe = E_reg_fast[:N_plot]
        
    # Q2: How closely does F_theta(x) = 0.80 x + 0.15 x^3 - theta^T Phi(x) match 0.80 x?
    x_eval = np.linspace(-2.2, 2.2, 500)
    phi_eval = np.array([np.ones_like(x_eval), x_eval, x_eval**2, x_eval**3])
    
    drift_target = 0.8 * x_eval
    drift_unreg = 0.8 * x_eval + 0.15 * x_eval**3 - np.dot(theta_final_pe[:, 0], phi_eval)
    drift_tiny  = 0.8 * x_eval + 0.15 * x_eval**3 - np.dot(theta_final_pe[:, 1], phi_eval)
    drift_reg   = 0.8 * x_eval + 0.15 * x_eval**3 - np.dot(theta_final_pe[:, 2], phi_eval)
    
    plt.rcParams.update({
        'font.size': 12.5,
        'axes.labelsize': 13.5,
        'axes.titlesize': 13.5,
        'legend.fontsize': 12.0,
        'xtick.labelsize': 12.5,
        'ytick.labelsize': 12.5,
        'mathtext.fontset': 'cm'
    })
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.6), dpi=300)
    
    # Left Panel: Parameter Convergence
    ax1.semilogy(steps, E_pe[0, :N_plot], label=r'Unreg. to $\theta_{\rm opt}$ ($\lambda = 0$)',
                 color='red', linestyle='-', linewidth=1.8)
    ax1.semilogy(steps, E_pe[1, :N_plot], label=r'Tiny reg. to $\theta_{\rm opt}$ ($\lambda = 10^{-6}$)',
                 color='blue', linestyle=':', linewidth=2.0)
    ax1.semilogy(steps, E_pe[2, :N_plot], label=r'Reg. to $\theta_{\rm opt}$ ($\lambda = 10^{-3}$)',
                 color='#EDB120', linestyle='--', linewidth=1.8)
    ax1.semilogy(steps, E_reg_pe, label=r'Reg. to $\hat{\theta}_*^\lambda$ ($\lambda = 10^{-3}$)',
                 color='#0072BD', linestyle='-.', linewidth=2.0)
    
    ax1.set_ylim([1e-5, 1e3])
    ax1.set_xlim([1, N_plot])
    ax1.set_xticks([0, 5000, 10000, 15000, 20000, 25000])
    ax1.set_xlabel(r'Adaptation Steps $n$')
    ax1.set_ylabel(r'Parameter Error Norm')
    ax1.set_title(r'Parameter Convergence ($\sigma = 0.18$)')
    ax1.grid(True, which='both', linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right', borderpad=0.35, labelspacing=0.25)
    
    # Right Panel: Closed-Loop Drift Return Map
    ax2.plot(x_eval, drift_target, 'k-', linewidth=2.0, label=r'Target Drift ($0.8x$)')
    ax2.plot(x_eval, drift_unreg, 'r--', linewidth=1.8, label=r'Unregularized ($\lambda = 0$)')
    ax2.plot(x_eval, drift_tiny, 'b:', linewidth=2.0, label=r'Tiny reg. ($\lambda = 10^{-6}$)')
    ax2.plot(x_eval, drift_reg, color='#EDB120', linestyle='-.', linewidth=1.8, label=r'Regularized ($\lambda = 10^{-3}$)')
    
    ax2.set_xlim([-2.2, 2.2])
    ax2.set_ylim([-2.5, 2.5])
    ax2.set_xlabel(r'State $x_n$')
    ax2.set_ylabel(r'Deterministic Drift $F_\theta(x_n)$')
    ax2.set_title(r'Closed-Loop Drift Return Map')
    ax2.grid(True, which='both', linestyle=':', alpha=0.6)
    ax2.legend(loc='lower right', borderpad=0.35, labelspacing=0.25)
    
    fig.tight_layout()
    fig.savefig(str(FIG_DIR / 'fig_part1_nominal_convergence.pdf'), format='pdf', bbox_inches='tight')
    plt.close(fig)
    print("Exported fig_part1_nominal_convergence.pdf successfully.")

if __name__ == '__main__':
    generate_nominal_figure()

# ==============================================================================
# ARCHIVAL CITATION
#   Galatolo, S., & Lippi, V. (2026). Autonomous Neural Adaptive Control as a
#   Self-Consistent Transfer Operator. Submitted to Journal of Nonlinear Science.
# ==============================================================================
