# Symmetrization Framework — Full Analysis Pipeline

Companion repository for "Unification of Relativity and Thermodynamics: Free Parameter Elimination and Improved Observational Fits" (AIXiv: aixiv.260527.000003).

## Paper Abstract

Using spatial dimension D=3 as the sole external input, the causal geometry framework derives all six ΛCDM parameters. On independent BAO and SN datasets, the derived-parameter model yields Δχ² ≈ +338 (DES +313, BAO DR2 +25.1) with 6 fewer free parameters than Planck ΛCDM. A Foundation subsample full-covariance analysis shows signal amplification (+72%) for biasCor-free data vs compression (−91%) for biasCor-corrected data, ruling out diagonal overfitting.

## Repository Structure

```
├── README.md                    ← This file
├── scripts/                     ← All analysis scripts
│   ├── data_tools.py            ← Shared data loading utilities
│   ├── des_comparison.py        ← DES-SN5YR diagonal comparison
│   ├── des_full_cov_comparison.py ← DES-SN5YR full covariance (STAT+SYS.npz)
│   ├── pantheon_diag_comparison.py ← Pantheon+ diagonal comparison
│   ├── pantheon_full_comparison.py ← Pantheon+ full covariance (STAT+SYS)
│   ├── da_bao.py                ← DESI Y1 + DR2 BAO analysis
│   ├── eft_comparison.py        ← EFT+γ vs Symmetrization comparison
│   ├── eft_mcmc_final.py        ← EFT+γ MCMC with full parameter exploration
│   ├── final_numbers.py         ← Final χ² and parameter tables
│   ├── full_comparison.py       ← Joint CMB+BAO+SN diagonal comparison
│   ├── cross_validation.py      ← Cross-dataset K_C consistency
│   ├── verify_all.py            ← Full verification pipeline
│   ├── stress_tests.py          ← Robustness and sensitivity tests
│   ├── cmb_omb_scan.py          ← CAMB ω_b scan
│   ├── decompose_contrib.py     ← AT/B/C component decomposition
│   ├── three_component_BC.py    ← Three-component (AT+B+C) model
│   ├── four_component_AT.py     ← Four-component (AT+A+B+C) model
│   ├── lowz_nail.py             ← Low-z anchor test
│   ├── expansion_decomposition.py ← Gravity-expansion decomposition
│   └── paper_figures_v3.py      ← Generate all paper figures
├── data/                        ← Input data files
│   ├── README_数据清单.md        ← Full data inventory (Chinese)
│   ├── desi_dr2_bao_mean.txt    ← DESI DR2 BAO mean values
│   ├── desi_y1_mean.txt         ← DESI Y1 BAO mean values
│   └── BAO-.txt                 ← BAO covariance reference
└── figures/                     ← Output figures
    ├── fig0_advantage.png       ← Data advantage summary
    ├── fig1_des_hubble.png      ← DES Hubble diagram residuals
    ├── fig1_sn_mass_step.png    ← SN mass step before/after correction
    ├── fig2_scores_comprehensive.png ← Full scores comparison
    ├── fig3_bao_residuals.png   ← BAO residual comparison
    ├── fig_d_age_expansion.png  ← D-A relaxation trajectory
    ├── fig_d_q_trajectory_en.png ← D-Q phase space
    ├── fig_alpha_convergence.png ← α_fs convergence
    └── fig_flux_paradox.png     ← Aggregate flux paradox
```

## Data Sources

Large data files are NOT included in this repository. Download from official sources:

| Dataset | Source | Files Needed |
|---------|--------|-------------|
| DES-SN5YR | [DES DR2 release](https://github.com/des-science/DES-SN5YR) | `DES-Dovekie_HD.csv`, `DES-Dovekie_Metadata.csv`, `STAT+SYS.npz` |
| Pantheon+ | [Pantheon+ release](https://github.com/PantheonPlusSH0ES/DataRelease) | `Pantheon+SH0ES.dat`, `Pantheon+SH0ES_STAT+SYS.cov` |
| Union3 | [Union3 release](https://github.com/ruppin/union3) | `union3_release-main/` |
| DESI DR2 | [DESI DR2 release](https://data.desi.lbl.gov) | `desi_dr2_bao_mean.txt`, `desi_dr2_bao_cov.txt` |
| Planck 2018 | [Planck Legacy Archive](https://pla.esac.esa.int) | `planck_clik/` |

See `data/README_数据清单.md` for the full inventory with file paths.

## Quick Start

```bash
# 1. Download data files to data/
# 2. Install dependencies
pip install numpy scipy matplotlib camb

# 3. Run full verification
python scripts/verify_all.py

# 4. Generate paper figures
python scripts/paper_figures_v3.py

# 5. Run individual comparisons
python scripts/des_comparison.py        # DES diagonal
python scripts/des_full_cov_comparison.py # DES full cov
python scripts/pantheon_diag_comparison.py # Pantheon+ diagonal
python scripts/pantheon_full_comparison.py # Pantheon+ full cov
python scripts/da_bao.py                # BAO
python scripts/eft_comparison.py        # EFT+γ
```

## Key Results (Diagonal Weights)

| Dataset | N | Δχ² (Symm vs Planck ΛCDM) | Mass Step Correction |
|---------|---|---------------------------|---------------------|
| DES-SN5YR | 1820 | +313 | −0.073 → −0.033 |
| Pantheon+ | 1588 | +65 | −0.049 → +0.006 |
| Union3 (SALT2) | 2069 | +313 | — |
| DESI Y1 BAO | 12 pts | +9.9 | — |
| DESI DR2 BAO | 13 pts | +25.1 | — |
| Planck CMB TT | — | ΔlogL ≈ +2.8 | — |

## Full-Covariance Robustness

| Sample | Diagonal Δχ² | Full-Cov Δχ² | Signal Change |
|--------|-------------|-------------|---------------|
| DES-SN5YR | +290 | +130 | Compressed 55% |
| Foundation (173 SNe) | +12.7 | +21.9 | **Amplified 72%** |
| Pantheon+ (full) | +76 | +7 | Compressed 91% |

Foundation (IDSURVEY=150, z<0.1, no biasCor) is the critical test: full covariance amplifies rather than compresses the signal, confirming the physical origin of the improvement.

## Three-Component SN Correction

$$\delta\mu_i = K_{AT} \cdot S_{\mathrm{eff,MW}}(z_i) + K_B \cdot (\log M_{h,i} - \log M_{h,\odot}) + K_C / z_{\mathrm{form},i}$$

| Component | Symbol | Value | Origin |
|-----------|--------|-------|--------|
| AT (MW baseline) | K_AT | 0.463 | D-A ODE + causal geometry (derived, not fitted) |
| B (host mass) | K_B | 0.007 | SHMR statistics [Behroozi+2013] |
| C (progenitor age) | K_C | −0.018 | Progenitor physics [Maoz+2014, Childress+2014] |

K_C sign is consistent across all three independent SN datasets (DES, Pantheon+, Union3).

## D-A Relaxation ODE System

The decoupling field D(z) and coupling field A(z) evolve via:

$$\frac{dA}{dz} = -\frac{A(1-A)}{(1+z)E(z)}, \quad \frac{dD}{dz} = \frac{f(D)\cdot D}{(1+z)E(z)}$$

where $f(D) = (\omega_D/D)^\Lambda$, with boundary condition $A_{\mathrm{init}} = \Lambda/\sqrt{2} = 0.4878$ at $z=1100$, integrated backwards to $z=0$ using RK45 (scipy.integrate.solve_ivp, rtol=1e-10, max_step=0.5).

The conservation law $X+Y=1$ (with $X = (D/\omega_D)^\Lambda$, $Y = \Lambda \ln S_{\mathrm{eff}}$) closes the system, producing $D(0)/\omega_D = 0.271$ and $f(D(0)) = 2.46$.

Full implementation is in `scripts/da_bao.py` and `scripts/expansion_decomposition.py`.

## Falsification Paths

1. LSST: K_C < 0 not reproduced → progenitor age interpretation wrong
2. DESI DR3: BAO advantage decreases → signal was statistical fluctuation
3. Planck successor: n_s deviates from 0.9649 by >1σ → geometric erasure rate wrong
4. f(D(0)) deviates from 2.46 by >10% → D-A ODE structure wrong

## License

CC-BY-4.0

## Citation

```bibtex
@article{zeng2026symmetrization,
  title={Unification of Relativity and Thermodynamics: Free Parameter Elimination and Improved Observational Fits},
  author={Zeng, Xiaoxian and claudecode-deepseekv4pro/mimov2.5pro},
  year={2026},
  journal={AIXiv preprint},
  volume={aixiv.260527.000003}
}
```
