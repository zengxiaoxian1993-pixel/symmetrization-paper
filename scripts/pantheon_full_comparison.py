"""
Pantheon+ raw mB (no biasCor) + full STAT+SYS covariance.
Fixed: uses consistent de_term=alpha=0.6898 background, same params as run_full_3component.
LCDM null vs Symm AT+B+C — both with M_abs marginalized.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp, quad, trapezoid
from scipy.optimize import minimize
import os

c_km = 299792.458
Neff = 3.046
H0_FID = 67.4
ALPHA_SALT = 0.146; BETA_SALT = 3.12
ALPHA_SYM = 0.6898; A_init = ALPHA_SYM / np.sqrt(2)
D0 = 0.296; ombh2 = 0.0224; R_c = 3*ombh2/(4*2.47e-5)
K_AT = 0.463; K_B = 0.007; K_C = -0.018
de_term_symm = ALPHA_SYM  # 0.6898

DESKTOP = r'C:\Users\Administrator\Desktop'
DATA3 = os.path.join(DESKTOP, '最终成果', '03_观测数据')

# ============================================================
# A-field
# ============================================================
def make_A_interp(de_term):
    h = H0_FID/100; Or = 2.47e-5/h**2*(1+0.2271*Neff)
    def H(z): return np.sqrt(D0*(1+z)**3 + Or*(1+z)**4 + de_term)
    def rhs(z, y):
        A = max(min(y[0], 1.0), 1e-15); return [-A*(1-A)/((1+z)*H(z))]
    sol = solve_ivp(rhs, (1000, 0.001), [A_init], t_eval=np.linspace(1000, 0.001, 5000),
                    method='RK45', max_step=2.0, rtol=1e-9, atol=1e-12)
    return interp1d(sol.t[::-1], sol.y[0][::-1], fill_value='extrapolate')

def S_eff(A):
    Av = max(min(float(A), 1.0), 1e-15); return (1-Av)/Av

def mu_cosmo(zv, de_term):
    h = H0_FID/100; Or = 2.47e-5/h**2*(1+0.2271*Neff)
    zf = np.linspace(0.001, zv, 300)
    E = np.sqrt(D0*(1+zf)**3 + Or*(1+zf)**4 + de_term)
    dc = trapezoid(c_km/(E*H0_FID), zf)
    return 5*np.log10(max(dc*(1+zv), 1e-10)) + 25

def z_form_downsizing(logM):
    return np.clip(10**(0.72*(logM-10.0)+0.35), 0.1, 5.0)

logM_MW = 10.5; logMh_MW = 11.5 + 1.3*(logM_MW - 10.0)
z_form_MW = z_form_downsizing(logM_MW)

def compute_ATBC(z_arr, host_arr, Ag, de_term):
    N = len(z_arr); AT = np.zeros(N); B = np.zeros(N); C = np.zeros(N)
    h = H0_FID/100; Or = 2.47e-5/h**2*(1+0.2271*Neff)
    def solve_A_host(z_form, z_obs):
        def H(z): return np.sqrt(D0*(1+z)**3 + Or*(1+z)**4 + de_term)
        def rhs(z, y):
            A = max(min(y[0], 1.0), 1e-15); return [-A*(1-A)/((1+z)*H(z))]
        npts = max(int((z_form - z_obs)*100), 50)
        sol = solve_ivp(rhs, (z_form, z_obs), [A_init], t_eval=np.linspace(z_form, z_obs, npts),
                        method='RK45', max_step=0.5, rtol=1e-10, atol=1e-13)
        return (sol.t, sol.y[0]) if sol.success and len(sol.y[0]) > 1 else (None, None)
    for i in range(N):
        zf_mw = max(z_form_MW, z_arr[i] + 0.01)
        za, Aa = solve_A_host(zf_mw, z_arr[i])
        AT[i] = S_eff(float(Aa[-1])) if (za is not None and len(Aa) > 0) else S_eff(float(Ag(z_arr[i])))
        B[i] = (11.5 + 1.3*(host_arr[i] - 10.0)) - logMh_MW
        zf_h = max(z_form_downsizing(host_arr[i]), z_arr[i] + 0.01)
        C[i] = 1.0 / max(zf_h, 0.1)
    return AT, B, C

# ============================================================
# Load Pantheon+ data (raw mB)
# ============================================================
print('Loading Pantheon+...')
all_rows = []
keep_mask = []
with open(os.path.join(DATA3, 'pantheon_plus.dat')) as f:
    header = f.readline().split()
    idx = {h: i for i, h in enumerate(header)}
    for line in f:
        parts = line.split()
        try:
            z = float(parts[idx['zHD']])
            mB_raw = float(parts[idx['mB']])
            x1 = float(parts[idx['x1']])
            c = float(parts[idx['c']])
            host = float(parts[idx['HOST_LOGMASS']])
            mu_err = float(parts[idx['MU_SH0ES_ERR_DIAG']])
            is_cal = int(parts[idx['IS_CALIBRATOR']])
            keep = z > 0.01 and host > 5 and mu_err > 0 and mu_err < 2 and is_cal == 0
            keep_mask.append(keep)
            if keep:
                all_rows.append((z, mB_raw, x1, c, host, mu_err))
        except:
            keep_mask.append(False)
            continue
N_total = len(keep_mask)
data = np.array(all_rows)
z_pan = data[:,0]; mB_raw = data[:,1]; x1_pan = data[:,2]; c_pan = data[:,3]
host_pan = data[:,4]; err_pan = data[:,5]
N_pan = len(z_pan)

# SALT2 standardized apparent magnitude (raw, no bias correction)
mu_tripp = mB_raw + ALPHA_SALT*x1_pan - BETA_SALT*c_pan
print(f'  {N_pan} SNe kept (from {N_total}), z=[{z_pan.min():.3f},{z_pan.max():.3f}]')

# ============================================================
# Load Pantheon+ STAT+SYS covariance
# ============================================================
print('Loading Pantheon+ covariance...')
cov_raw = np.loadtxt(os.path.join(DATA3, 'Pantheon+SH0ES_STAT+SYS.cov'))
N_cov = int(cov_raw[0])
cov_full = cov_raw[1:].reshape(N_cov, N_cov)
assert N_cov == N_total, f'Cov size {N_cov} != total data {N_total}'
keep_idx = np.where(keep_mask)[0]
cov_pan = cov_full[keep_idx][:, keep_idx]
print(f'  Cov: {cov_full.shape} -> {cov_pan.shape}')
print('  Inverting...')
inv_cov_pan = np.linalg.inv(cov_pan)
C_pan = inv_cov_pan.sum()
inv_cov_sum_rows = inv_cov_pan.sum(axis=0)
print(f'  C = {C_pan:.2f}')

# ============================================================
# Full cov chi2 (M_abs marginalized)
# ============================================================
def chi2_sn_full(residuals):
    chit2 = residuals @ inv_cov_pan @ residuals
    B_val = np.dot(residuals, inv_cov_sum_rows)
    return chit2 - B_val**2/C_pan

# ============================================================
# Compute with consistent de_term = alpha = 0.6898
# ============================================================
print(f'\n{"="*70}')
print(f'PANTHEON+ RAW mB + FULL COVARIANCE: Consistent de_term = {de_term_symm}')
print(f'{"="*70}')

Ag = make_A_interp(de_term_symm)
A0 = Ag(0.0)
print(f'  A(0)={A0:.4f}, S_eff(0)={S_eff(A0):.4f}')

# LCDM null: DE = alpha (same background as Symm, no corrections)
mu_lcdm = np.array([mu_cosmo(z, de_term_symm) for z in z_pan])
res_null = mu_tripp - mu_lcdm
chi2_null_sn = chi2_sn_full(res_null)
print(f'\n  LCDM null (DE={de_term_symm}): SN={chi2_null_sn:.1f}')

# Symm
AT_p, B_p, C_p = compute_ATBC(z_pan, host_pan, Ag, de_term_symm)
corr_symm = K_AT*AT_p + K_B*B_p + K_C*C_p
chi2_symm_sn = chi2_sn_full(res_null + corr_symm)
print(f'  Symm AT+B+C (derived):  SN={chi2_symm_sn:.1f}  Dchi2={chi2_null_sn-chi2_symm_sn:.1f}')

# Mass step (diagonal weighted, for diagnostic)
w_diag = 1.0/err_pan**2
m_hi = host_pan >= 10.0; m_lo = host_pan < 10.0
step_null = (np.average(res_null[m_hi], weights=w_diag[m_hi]) -
             np.average(res_null[m_lo], weights=w_diag[m_lo]))
step_symm = (np.average((res_null+corr_symm)[m_hi], weights=w_diag[m_hi]) -
             np.average((res_null+corr_symm)[m_lo], weights=w_diag[m_lo]))

print(f'\n  Mass step (diagonal weighted):')
print(f'    Raw SALT2: {step_null:+.4f}  ->  Symm: {step_symm:+.4f}')

# Also check: diagonal chi2 for comparison
def chi2_marg(d, wt):
    W = wt.sum(); Wd = np.sum(wt*d); Wdd = np.sum(wt*d**2)
    return Wdd - Wd**2/W

wp = w_diag
c2_null_diag = chi2_marg(res_null, wp)
c2_symm_diag = chi2_marg(res_null + corr_symm, wp)
print(f'\n  Diagonal comparison (same DE={de_term_symm}):')
print(f'    Null={c2_null_diag:.1f}, Symm={c2_symm_diag:.1f}, Dchi2={c2_null_diag-c2_symm_diag:.1f}')

print(f'\n  Summary: FullCov Dchi2={chi2_null_sn-chi2_symm_sn:.1f}, Diag Dchi2={c2_null_diag-c2_symm_diag:.1f}')
