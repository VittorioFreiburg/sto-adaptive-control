# Autonomous Adaptive Control as a Self-Consistent Transfer Operator
### Code, Simulation Suite, and Reproducibility Archive

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24112800.svg)](https://doi.org/10.5281/zenodo.24112800)
[![arXiv](https://img.shields.io/badge/arXiv-2611.15649-b31b1b.svg)](https://arxiv.org/abs/2611.15649)
[![GitHub Release](https://img.shields.io/github/v/release/VittorioFreiburg/sto-adaptive-control?label=GitHub%20Release&color=181717&logo=github)](https://github.com/VittorioFreiburg/sto-adaptive-control/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![MATLAB](https://img.shields.io/badge/MATLAB-R2020b%2B-orange.svg)](https://www.mathworks.com/products/matlab.html)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)

This repository contains the simulation code, Ulam transfer-operator discretization solvers, precomputed Monte Carlo datasets, figure-generation scripts, and reproducibility documentation for:

> **Autonomous Adaptive Control as a Self-Consistent Transfer Operator**  
> **Stefano Galatolo** (Dipartimento di Matematica, Università di Pisa) and **Vittorio Lippi** (Calejo Hybrid Intelligence AB)  
> *Preprint:* [arXiv:2611.15649](https://arxiv.org/abs/2611.15649) · *Submitted to:* *Journal of Machine Learning Research* (2026)

---

## Contents

- [Theoretical overview](#theoretical-overview)
- [Supplementary reproducibility documentation](#supplementary-reproducibility-documentation)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Figure-to-script mapping](#figure-to-script-mapping)
- [Reproducibility notes](#reproducibility-notes)
- [Building the paper](#building-the-paper)
- [Citation](#citation) · [Authors & maintainers](#authors--maintainers) · [License](#license)

---

## Theoretical overview

When an adaptive controller updates its parameters online while interacting with a physical plant, the physical state distribution and the controller parameters form an inextricably coupled dynamical system. Offline calibration breaks down at deployment due to **Action Error**—the failure of invariance caused by feedback-induced distributional shifts.

This codebase implements and validates the **Self-Consistent Transfer Operator (STO)** framework on the **reflected noisy Duffing-type cubic control system** $x_{n+1} = \mathfrak{r}_2\big(1.05\,x_n + 0.15\,x_n^3 + u_n + \xi_n\big)$ on $X=[-2,2]$:

1. **Barycentric representation & monokinetic collapse**: ambient measures $\mu \in \mathcal{P}_\Theta^1(X \times \Theta)$ factorize through the parameter barycenter $\mathcal{R}(\mu) = \int \theta\, d\mu$, guaranteeing one-step collapse onto the monokinetic manifold $\mathscr{M}_{\rm mono}$ (Proposition 2, §2) and eliminating spurious multi-controller equilibria.
2. **Equilibrium existence via Brouwer degree**: stationary equilibria $(\mu_{\theta_*},\theta_*)$ correspond bijectively to zeros of the reduced learning field $\overline{G}(\theta_*) = 0$ (Theorem 7, §4). Coercivity and Brouwer degree guarantee existence without requiring global convexity (Theorem 10, §4).
3. **Linear response & time-scale separation**: under a spectral gap on the frozen physical operator, the reduced Jacobian decomposes into the static feature Gram matrix $H_*$ and the statistical linear-response sensitivity $C_* R_* B_*$ of the invariant measure $\mu_{\theta_*}$ (Theorem 14, §5; Proposition 20, §6):
   $$D\overline{G}(\theta_*) = H_* + C_* R_* B_* = \mathcal{J}_*, \qquad \lambda_j^{\rm slow}(\delta) = 1 - \delta \lambda_j(\widehat\Gamma \mathcal{J}_*) + o(\delta).$$
   Tikhonov regularization $\lambda\|\theta-\theta_c\|^2/2$ introduces an $O(\lambda)$ equilibrium shift $\theta_*^\lambda = \theta_{\rm opt} - \lambda Q_{\rm opt}^{-1}(\theta_{\rm opt}-\theta_c) + o(\lambda)$ while accelerating slow-manifold convergence (Proposition 29, §7.3).
4. **Weak excitation vs. persistent excitation**: weak excitation ($\sigma = 0.10$) contracts state variance around the origin, collapsing $\lambda_{\min}(H_*)$ by $28.6\times$ and stalling cubic identification, whereas persistent stochastic excitation ($\sigma = 0.18$) expands the stationary support and restores full parameter identifiability (§8.3.1).
5. **Loss of linear stability**: when the learning rate $\delta$ crosses the linear stability threshold $\delta_c = 2/\lambda_{\max}(H_*)$ (where the leading slow multiplier crosses $-1$), the coupled system transitions from damped alternating concentration into a bounded period-2 regime ($\delta \in (\delta_c, 2.19)$) and then secondary macroscopic dispersion across $[-2, 2]$ for $\delta \gtrsim 2.19$ (§8.3.3).

### Key findings

| Loss of stability & density dispersion (Figs. 7–8) | Time-scale separation & spectral rates (Fig. 3) | Action-error recovery (Fig. 6) |
| :---: | :---: | :---: |
| <img src="assets/density_shattering.png" width="100%" alt="Density dispersion beyond the stability threshold" /> | <img src="assets/timescale_and_reg.png" width="100%" alt="Multi-timescale spectral validation" /> | <img src="assets/action_error_recovery.png" width="100%" alt="Action error recovery" /> |

---

## Supplementary reproducibility documentation

Complete experimental protocols and quantitative verification audits supporting Section 8 of the JMLR manuscript are compiled in:

- **[`docs/supplementary_reproducibility.pdf`](docs/supplementary_reproducibility.pdf)** — *Supplementary Reproducibility Documentation: Autonomous Adaptive Control as a Self-Consistent Transfer Operator*

Contents of `supplementary_reproducibility.pdf`:
- **Section S1 — Reproducibility Details and Algorithmic Protocols (Table S1):** full initial conditions $(x_0^{(i)}, \theta_0)$, random seeds (`rng(42)` and $s \in \{1,\ldots,10\}$), ensemble sizes $N \in \{10^2, 10^4, 10^5\}$, realization counts $R$, resulting equilibrium/final parameter vectors for Figs. 2–9 and Fig. S1, and the explicit three-phase offline pre-training, frozen deployment burn-in, and online STO adaptation equations.
- **Section S2 — Numerical Implementation Audits and Operator Verification:** analytical and empirical **boundary-reflection bias** audits $\Delta G_{\rm refl}$ across stationary and transient regimes; **finite-ensemble fluctuation** floor scaling $O(\sigma\sqrt{\delta/N})$; **regularization shift** Ulam cross-checks for $\lambda \in \{10^{-6}, 10^{-3}\}$; finite-$\delta$ **Schur-complement flip boundary** ($\delta_{c,\rm flip} = 2/\lambda_{\max}(M_{\rm flip}) \approx 1.981814$); and **$M \in \{600, 1{,}200, 2{,}400\}$ Ulam verification** with central finite-difference checks of $D\overline{G}(\theta_*) = H_* + C_*R_*B_*$ (matching to $1.19\times 10^{-8}$).
- **Section S3 — Deployment Mismatch Ablation and Matched-Baseline Control (Table S2 & Figure S1):** discretized invariance-residual ablation $\lVert r_{A,h}\rVert_{\ell^1} = \lVert P_{{\rm dep},h}(\theta_{\rm off})\mu_{{\rm off},h} - \mu_{{\rm off},h}\rVert_{\ell^1}$ separating baseline-gain relaxation ($-0.80x \to -0.25x$) from process-noise change ($\sigma: 0.10 \to 0.18$), plus the matched-baseline control confirming $\mathfrak{R}_A = 0$ (**Figure S1**, `figures/fig_part2_escaping_trap_offline.pdf`).

---

## Repository structure

```text
.
├── reproduce_all.m                  # Entry point: regenerates all paper & supplement figures ('quick' / 'full')
├── docs/
│   └── supplementary_reproducibility.pdf   # Clean archived reproducibility supplement (Sections S1–S3, Fig. S1)
│
├── matlab/                          # Experiments (MATLAB R2020b+, base MATLAB only)
│   ├── fast_theorem74_convergence_sto.m          # Time-scale sweep over δ, Prop. 29 shift       (§8.2, Fig. 3)
│   ├── persistent_excitation_regularized_sto.m   # Nominal adaptation, weak vs. persistent excitation (§8.2, §8.3.1, Figs. 2, 5)
│   ├── run_revised_section8_experiments.m        # Ulam operator, linear response C*R*B*, FD checks, deployment ablation (§8.1–8.3.2, Fig. 4, Table S2)
│   ├── fig_linear_response_contribution.m        # Stand-alone generator of Fig. 4 (writes data/data_fig4_linear_response.mat)
│   ├── validate_theoretical_sto.m                # Two-phase deployment & action-error recovery  (§8.3.2, Fig. 6, Fig. S1)
│   ├── bifurcation_stability_loss_sto.m          # Large-δ sweep, bifurcation diagram, density dispersion (§8.3.3, Figs. 7, 8)
│   ├── mlp_nonconvex_proof_sto.m                 # Non-convex MLP compensator (p = 25)            (§8.4, Fig. 9)
│   ├── regenerate_all_section8_figures.m         # Fast vector-PDF renderer for Figs. 4–8 & Fig. S1 from data/*.mat
│   ├── raster_scatter_layer.m                    # High-DPI raster layer helper for dense bifurcation scatter (Fig. 7)
│   └── sto_paths.m                               # Canonical repository path helper (data/, figures/, results/)
│
├── python/                          # Vector-PDF renderers for Figs. 2, 3, 4 (read data/*.mat)
│   ├── plot_nominal.py                           # Figure 2
│   ├── plot_theorem74.py                         # Figure 3 (+ supplementary diagnostic)
│   └── plot_fig4.py                              # Figure 4
│
├── data/                            # Precomputed datasets (see data/README.md for variable inventory)
│   ├── data_part1_nominal.mat
│   ├── data_fast_theorem74.mat
│   ├── data_validate_theoretical.mat
│   ├── data_bifurcation_sweep.mat
│   └── data_fig4_linear_response.mat
│
├── figures/                         # Vector PDFs for main paper (Figs. 2–9) and supplement (Fig. S1)
│   └── supplementary/               # Auxiliary diagnostic figures
├── results/                         # Plain-text metric logs exported by the experiment scripts
├── paper/                           # LaTeX sources of the JMLR manuscript & supplement
├── assets/                          # PNG previews embedded in this README
│
├── requirements.txt                 # Python dependencies (NumPy, SciPy, Matplotlib)
├── CITATION.cff                     # Citation metadata (GitHub "Cite this repository")
├── .zenodo.json                     # Zenodo release metadata
└── LICENSE                          # MIT License (code)
```

All scripts locate `data/`, `figures/`, and `results/` relative to the repository root via `matlab/sto_paths.m` or `Path(__file__).resolve()`, so they can be invoked from any working directory.

---

## Quick start

### Requirements
- **MATLAB** R2020b or later (base MATLAB, no toolboxes required).
- **Python** 3.9+ with `pip install -r requirements.txt` (used by the vector renderers in `python/`; `reproduce_all` falls back gracefully if Python/Matplotlib is unavailable, and `regenerate_all_section8_figures` includes a MATLAB vector fallback for Fig. 4).

### 1. Regenerate all figures from precomputed data (< 1 minute)
The heavy Monte Carlo ensembles ($N = 10^5$ particles, up to $4\times 10^4$ steps) are stored in `data/`. From the repository root:

```bash
matlab -batch "reproduce_all('quick')"
```

(Or `reproduce_all('quick')` inside the MATLAB desktop.) All 8 numerical PDFs of the main paper (Figs. 2–9) plus Fig. S1 of the supplement are written to `figures/`.

### 2. Recompute everything from scratch (10–20 minutes)
Re-runs every Monte Carlo and Ulam simulation with fixed seed `rng(42)`, updating `data/`, `results/`, and `figures/`:

```bash
matlab -batch "reproduce_all('full')"
```

---

## Figure-to-script mapping

Figure 1 in the main paper (`fig:block_diagram`) is a TikZ diagram defined directly in LaTeX (`Empirical_test.tex`). All numerical figures in the main paper (**Figures 2–9**) and the supplementary reproducibility document (**Figure S1**) are reproduced by the commands below (run from the repository root):

| Figure | Location | Output PDF | Full simulation command | Fast re-render command (from `data/*.mat`) |
| :--- | :--- | :--- | :--- | :--- |
| **Fig. 2** | Main §8.2 | `figures/fig_part1_nominal_convergence.pdf` | `matlab -batch "addpath('matlab'); persistent_excitation_regularized_sto; fast_theorem74_convergence_sto(); exit"` then `python python/plot_nominal.py` | `python python/plot_nominal.py` |
| **Fig. 3** | Main §8.2 | `figures/fig_part1_timescale_and_reg.pdf` *(+ diagnostic)* | `matlab -batch "addpath('matlab'); fast_theorem74_convergence_sto()"` | `python python/plot_theorem74.py` |
| **Fig. 4** | Main §8.2.1 | `figures/fig_linear_response_contribution.pdf` | `matlab -batch "addpath('matlab'); fig_linear_response_contribution()"` *(or `run_revised_section8_experiments()`)* then `python python/plot_fig4.py` | `python python/plot_fig4.py` *(or `matlab -batch "addpath('matlab'); regenerate_all_section8_figures()"`) * |
| **Fig. 5** | Main §8.3.1 | `figures/fig_part2_identifiability_trap_pe.pdf` | `matlab -batch "addpath('matlab'); persistent_excitation_regularized_sto"` | `matlab -batch "addpath('matlab'); regenerate_all_section8_figures()"` |
| **Fig. 6** | Main §8.3.2 | `figures/fig_part2_action_error_recovery.pdf` | `matlab -batch "addpath('matlab'); validate_theoretical_sto"` | `matlab -batch "addpath('matlab'); regenerate_all_section8_figures()"` |
| **Fig. 7** | Main §8.3.3 | `figures/fig_part2_bifurcation_diagram.pdf` | `matlab -batch "addpath('matlab'); bifurcation_stability_loss_sto"` | `matlab -batch "addpath('matlab'); regenerate_all_section8_figures()"` |
| **Fig. 8** | Main §8.3.3 | `figures/fig_part2_density_shattering.pdf` *(+ diagnostic)* | `matlab -batch "addpath('matlab'); bifurcation_stability_loss_sto"` | `matlab -batch "addpath('matlab'); regenerate_all_section8_figures()"` |
| **Fig. 9** | Main §8.4 | `figures/fig5_mlp_convergence.pdf` | `matlab -batch "addpath('matlab'); mlp_nonconvex_proof_sto"` | `matlab -batch "addpath('matlab'); mlp_nonconvex_proof_sto"` |
| **Fig. S1** | Supplement §S3 | `figures/fig_part2_escaping_trap_offline.pdf` | `matlab -batch "addpath('matlab'); validate_theoretical_sto"` | `matlab -batch "addpath('matlab'); regenerate_all_section8_figures()"` |

To run all Ulam cross-checks, central finite-difference Jacobian checks ($D\overline{G}(\theta_*) = H_* + C_*R_*B_*$), and the Table S2 deployment ablation in the MATLAB console:

```bash
matlab -batch "addpath('matlab'); results = run_revised_section8_experiments();"
```

---

## Reproducibility notes

- **Seeds.** All stochastic particle experiments start from MATLAB's Mersenne Twister with `rng(42)`; the secondary stability threshold in §8.3.3 is additionally evaluated across $R=10$ seeds $s \in \{1,\ldots,10\}$. Complete initial conditions, seeds, and final parameter vectors are tabulated in Table S1 of [`docs/supplementary_reproducibility.pdf`](docs/supplementary_reproducibility.pdf).
- **Precomputed datasets.** Particle ensembles are deterministic given the seed, and the stored `.mat` files in `data/` contain the exact numerical trajectories behind the published figures.
- **Figure 2 common horizon.** In Fig. 2 (left panel), `E_reg_fast` in `data_fast_theorem74.mat` spans 25,000 steps while `E_pe` in `data_part1_nominal.mat` spans 40,000 steps; `python/plot_nominal.py` plots all curves over the common 25,000-step horizon without synthetic resampling.
- **Logs.** `results/*.log` store the plain-text spectral and parameter-metric summaries exported by the experiment scripts.

---

## Building the paper

The finalized JMLR LaTeX sources are in `paper/` and automatically load the figures from `../figures/` via `\graphicspath`:

```bash
cd paper
pdflatex main_JMRL_predictive.tex
bibtex main_JMRL_predictive
pdflatex main_JMRL_predictive.tex && pdflatex main_JMRL_predictive.tex
pdflatex JMLR_supplement.tex && pdflatex JMLR_supplement.tex
```

`main_JMRL_predictive.tex` is the master manuscript (inputting `duffing_example_section_control_explained.tex` and `Empirical_test.tex`), and `JMLR_supplement.tex` compiles the supplementary reproducibility document using `main_JMRL_predictive.aux` via `xr-hyper`.

---

## Citation

The Zenodo **Concept DOI** [`10.5281/zenodo.24112800`](https://doi.org/10.5281/zenodo.24112800) always resolves to the latest archived release of this repository (`v1.1.0` is archived at [`10.5281/zenodo.25107039`](https://doi.org/10.5281/zenodo.25107039); `v1.0.0` is archived at [`10.5281/zenodo.24112802`](https://doi.org/10.5281/zenodo.24112802)). If you use this codebase or the theoretical results in your research, please cite:

```bibtex
@article{GalatoloLippi2026STO,
  title         = {Autonomous Adaptive Control as a Self-Consistent Transfer Operator},
  author        = {Galatolo, Stefano and Lippi, Vittorio},
  year          = {2026},
  eprint        = {2611.15649},
  archivePrefix = {arXiv},
  primaryClass  = {math.DS},
  url           = {https://arxiv.org/abs/2611.15649},
  note          = {Submitted to Journal of Machine Learning Research}
}

@software{GalatoloLippi2026STOCode,
  title     = {Autonomous Adaptive Control as a Self-Consistent Transfer Operator — Code and Reproducibility Archive},
  author    = {Galatolo, Stefano and Lippi, Vittorio},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24112800},
  url       = {https://github.com/VittorioFreiburg/sto-adaptive-control}
}
```

---

## Authors & maintainers

- **Stefano Galatolo** — Dipartimento di Matematica, Università di Pisa (`stefano.galatolo@unipi.it`, [ORCID: 0000-0003-3934-5412](https://orcid.org/0000-0003-3934-5412))
- **Vittorio Lippi** — Calejo Hybrid Intelligence AB (`vittorio.lippi@calejo.ai`, [ORCID: 0000-0001-5520-8974](https://orcid.org/0000-0001-5520-8974))

<details>
<summary><b>AMS MSC (2020) & mathematical summary</b></summary>

- **MSC 2020:** `37A30` / `37C30` (ergodic theory & transfer operators), `37H05` (random dynamical systems), `93C40` (adaptive control), `68T07` (artificial neural networks).
- **Operator framework:** self-consistent transfer operator $\mathcal{L}_\delta(\mu) = (\iota \circ \Phi_\delta \circ \mathcal{R})(\mu)$, barycentric parameter marginal $\mathcal{R}(\mu) = \int \theta\, d\mu$, monokinetic invariant manifold $\mathscr{M}_{\rm mono}$, Perron–Frobenius operator $P_\theta$ on $\mathrm{SM}(X)$.
- **Core identities:** Brouwer-degree equilibrium existence ($\overline{G}(\theta_*) = 0$); linear-response decomposition $D\overline{G}(\theta_*) = H_* + C_* R_* B_* = \mathcal{J}_*$ with zero-mass resolvent $R_* = (\operatorname{Id} - P_{\theta_*})^{-1}|_{V(X)}$; slow multiplier perturbation $\lambda_j^{\rm slow}(\delta) = 1 - \delta \lambda_j(\widehat\Gamma \mathcal{J}_*) + o(\delta)$; regularization shift (Prop. 29); linear stability threshold $\delta_c = 2 / \lambda_{\max}(H_*)$.
- **Closed-loop phenomena:** autonomous online adaptation, two-phase offline-to-online deployment mismatch, discretized invariance residual $\lVert r_{A,h}\rVert_{\ell^1} = \lVert P_{{\rm dep},h}(\theta_{\rm off})\mu_{{\rm off},h} - \mu_{{\rm off},h}\rVert_{\ell^1}$, weak vs. persistent stochastic excitation, baseline gain matching.
</details>

---

## License

The code in this repository is licensed under the [MIT License](LICENSE).
The manuscript documentation and supplementary reproducibility guide are licensed under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
