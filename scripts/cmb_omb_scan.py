"""CMB omega_b scan with framework fixed parameters."""
import numpy as np
import camb

# Framework parameters (all fixed)
Lambda = 0.6898; omega_D = 0.296; cos2theta = 0.01858
Omega_m = omega_D + cos2theta
h2_self = (1-Lambda)/Lambda + cos2theta*Lambda*(1-Lambda)
H0_self = 100 * np.sqrt(h2_self)
ns_val = 0.9649
As_val = 2.11e-9
tau_val = 0.054  # Planck 2018 best-fit

# Scan ombh2
ombh2_scan = np.linspace(0.0200, 0.0250, 11)
results = []

print(f'Fixed: Om={Omega_m:.4f}, H0={H0_self:.1f}, ns={ns_val}, As={As_val:.2e}')
print(f'{"ombh2":>8}  {"omch2":>8}  {"100*theta":>10}  {"r_s":>8}  {"TT_like":>8}')
print('-' * 55)

for ombh2 in ombh2_scan:
    omch2 = Omega_m * h2_self - ombh2

    pars = camb.set_params(H0=H0_self, ombh2=ombh2, omch2=omch2,
                           omk=0, tau=tau_val,
                           As=As_val, ns=ns_val,
                           WantTransfer=True, WantCls=True,
                           lmax=2500)
    results_camb = camb.get_results(pars)

    # Derived parameters
    derived = results_camb.get_derived_params()
    r_s = derived['rdrag']
    theta_MC = derived['thetastar']

    # Get TT spectrum
    cls = results_camb.get_cmb_power_spectra(pars, CMB_unit='muK')
    tt = cls['total'][2:2501, 0]  # TT, ell=2..2500

    # Simple TT chi2: compare first few acoustic peaks to Planck values
    # Rough estimator: use theta_MC and peak positions
    # More importantly: compute basic spectrum properties

    # For quick comparison: just compute l=200-800 TT power ratio (odd/even peaks)
    # This is the baryon signature
    ell = np.arange(2, 2501)

    # Approximate chi2 contribution from peak region (l~200-800)
    # Using a simplified estimator based on theta_MC and r_s
    results.append({
        'ombh2': ombh2, 'omch2': omch2,
        'r_s': r_s, 'theta_100': theta_MC,
        'TT_mean_200_800': np.mean(tt[198:799])
    })

    print(f'{ombh2:8.4f}  {omch2:8.4f}  {theta_MC:10.4f}  {r_s:8.2f}  {np.mean(tt[198:799]):8.1f}')

# Summary
print('\n--- Key values ---')
print(f'BBN ombh2: 0.0224 -> omch2={Omega_m*h2_self-0.0224:.4f}')
print(f'EM(pi/2) : 0.0222 -> omch2={Omega_m*h2_self-0.0222:.4f}')
print(f'EM(82.2):  0.0243 -> omch2={Omega_m*h2_self-0.0243:.4f}')

# Best theta_MC from Planck: 1.0409 +/- 0.0003
print(f'\nPlanck theta_MC: 1.0409 +/- 0.0003')
for r in results:
    diff = abs(r['theta_100'] - 1.0409) / 0.0003
    print(f'  ombh2={r["ombh2"]:.4f}: theta={r["theta_100"]:.4f} ({diff:.1f}sigma)')
