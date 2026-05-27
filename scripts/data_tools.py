"""
Data tools for local expansion / Host Mass Step analysis.

Bundles common functions:
- A-field evolution
- S_eff integral
- Pantheon+ data loading
- Downsizing / SHMR relations
- BAO data loading
"""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import interp1d

# Constants
c_km = 299792.458
D0 = 0.30
N_eff = 3.046
ALPHA = 0.69
A_init = ALPHA / np.sqrt(2)  # 0.4879
ombh2_val = 0.0224
R_c = 3 * ombh2_val / (4 * 2.47e-5)

# ============================================================
# A-field evolution
# ============================================================
def solve_A(H0=68.0):
    """Solve A(z) with LCDM background."""
    h = H0 / 100
    Or = 2.47e-5 / h**2 * (1 + 0.2271 * N_eff)
    OL = 1 - D0

    def H(z):
        return np.sqrt(D0 * (1+z)**3 + Or * (1+z)**4 + OL)

    def rhs(z, y):
        A = max(min(y[0], 1.0), 1e-15)
        return [-A * (1-A) / ((1+z) * H(z))]

    sol = solve_ivp(rhs, (1000, 0.001), [A_init],
                    t_eval=np.linspace(1000, 0.001, 5000),
                    method='RK45', max_step=2.0, rtol=1e-9, atol=1e-12)
    return sol.t[::-1], sol.y[0][::-1]

def make_A_interp(H0=68.0):
    """Return interpolation function A(z)."""
    z_arr, A_arr = solve_A(H0)
    return interp1d(z_arr, A_arr, fill_value='extrapolate')

# ============================================================
# S_eff and integral
# ============================================================
def S_eff(zv, A_interp):
    """Minimum entropy production rate: (1-A)/A."""
    A = max(min(float(A_interp(zv)), 1.0), 1e-15)
    return (1 - A) / A

def H_lcdm(zv, H0=68.0):
    """LCDM Hubble parameter."""
    h = H0 / 100
    Or = 2.47e-5 / h**2 * (1 + 0.2271 * N_eff)
    return np.sqrt(D0 * (1+zv)**3 + Or * (1+zv)**4 + (1-D0))

def seff_integrand(zv, A_interp):
    """S_eff(z) / (H(z) * (1+z))."""
    return S_eff(zv, A_interp) / (H_lcdm(zv) * (1+zv))

def I_integral(z_lo, z_hi, A_interp):
    """Integral of S_eff/(H*(1+z)) from z_lo to z_hi."""
    if z_hi <= z_lo + 0.001:
        return 0
    val, _ = quad(lambda z: seff_integrand(z, A_interp), z_lo, z_hi, limit=200)
    return val

# ============================================================
# Downsizing relation
# ============================================================
def z_form_downsizing(logM):
    """Formation redshift from Downsizing (SDSS+COSMOS).
    log10(z_form) = 0.72 * log10(M*/10^10) + 0.35
    Capped at z=5 to avoid unphysical values."""
    log_z = 0.72 * (logM - 10.0) + 0.35
    return min(max(10**log_z, 0.1), 5.0)

# ============================================================
# SHMR (Stellar Mass - Halo Mass Relation)
# ============================================================
def logM_halo(logM_star):
    """Halo mass from stellar mass (Behroozi 2013).
    log10(M_h) = 11.5 + 1.3 * log10(M*/10^10)."""
    return 11.5 + 1.3 * (logM_star - 10.0)

# Milky Way reference
logM_MW = 10.5  # stellar mass
logMh_MW = logM_halo(logM_MW)  # halo mass

# ============================================================
# Pantheon+ data loading
# ============================================================
def load_pantheon_plus(path=r'C:\Users\Administrator\Desktop\pantheon_plus.dat',
                       z_min=0.01, err_max=2.0):
    """Load Pantheon+ data with raw SALT2 parameters.

    Returns: dict with keys 'z', 'mB', 'x1', 'c', 'host_mass', 'mu_err', 'm_b_corr'
    """
    data = []
    with open(path) as f:
        header = f.readline().split()
        idx = {h: i for i, h in enumerate(header)}
        for line in f:
            parts = line.split()
            try:
                z = float(parts[idx['zHD']])
                mB = float(parts[idx['mB']])
                x1 = float(parts[idx['x1']])
                c = float(parts[idx['c']])
                host_mass = float(parts[idx['HOST_LOGMASS']])
                mu_err = float(parts[idx['MU_SH0ES_ERR_DIAG']])
                m_b_corr = float(parts[idx['m_b_corr']])
                if z > z_min and host_mass > 5 and mu_err > 0 and mu_err < err_max:
                    data.append((z, mB, x1, c, host_mass, mu_err, m_b_corr))
            except:
                continue

    data = np.array(data)
    return {
        'z': data[:, 0],
        'mB': data[:, 1],
        'x1': data[:, 2],
        'c': data[:, 3],
        'host_mass': data[:, 4],
        'mu_err': data[:, 5],
        'm_b_corr': data[:, 6],
    }

def compute_mu_tripp(mB, x1, c, alpha=0.146, beta=3.12, M_abs=-19.25):
    """Standard Tripp standardization (no mass step)."""
    return mB - M_abs + alpha * x1 - beta * c

def mu_lcdm(zv, H0=68.0):
    """LCDM distance modulus."""
    zf = np.linspace(0.001, zv, 300)
    E = np.sqrt(D0 * (1+zf)**3 + 2.47e-5/(0.68**2) * (1+0.2271*N_eff) * (1+zf)**4 + (1-D0))
    dc = np.trapezoid(c_km / (E * H0), zf)
    return 5 * np.log10(max(dc * (1+zv), 1e-10)) + 25

# ============================================================
# BAO data loading
# ============================================================
def load_bao(mean_path=r'C:\Users\Administrator\Desktop\desi_y1_mean.txt',
             cov_path=r'C:\Users\Administrator\Desktop\BAO-.txt'):
    """Load DESI Y1 BAO data."""
    bao_data = []
    with open(mean_path) as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) == 3:
                bao_data.append((float(parts[0]), float(parts[1]), parts[2]))

    bao_cov = np.loadtxt(cov_path)
    bao_inv = np.linalg.inv(bao_cov)
    bao_z = np.array([d[0] for d in bao_data])
    bao_val = np.array([d[1] for d in bao_data])
    bao_type = [d[2] for d in bao_data]

    return {
        'z': bao_z,
        'val': bao_val,
        'type': bao_type,
        'cov': bao_cov,
        'inv': bao_inv,
    }

# ============================================================
# Model: local expansion excess
# ============================================================
def compute_delta_model(host_mass, z_obs, A_interp, model='B'):
    """Compute the mass-dependent delta for each SN.

    Models:
      A: (logM - 10)  [simple log-linear]
      B: (logM - 10) * I_Seff  [with S_eff integral]
      C: (logMh - logMh_MW) * I_Seff  [with SHMR]
      D: (logM - 10) * (z_form - z_obs)  [formation age]
    """
    N = len(host_mass)
    delta = np.zeros(N)

    for i in range(N):
        logM = host_mass[i]
        z = z_obs[i]

        if model == 'A':
            delta[i] = logM - 10.0

        elif model == 'B':
            z_form = z_form_downsizing(logM)
            z_form = max(z_form, z + 0.01)
            I = I_integral(z, z_form, A_interp)
            delta[i] = (logM - 10.0) * I

        elif model == 'C':
            logMh = logM_halo(logM)
            z_form = z_form_downsizing(logM)
            z_form = max(z_form, z + 0.01)
            I = I_integral(z, z_form, A_interp)
            delta[i] = (logMh - logMh_MW) * I

        elif model == 'D':
            z_form = z_form_downsizing(logM)
            delta[i] = (logM - 10.0) * max(z_form - z, 0.01)

    return delta

def fit_model(delta, residuals, mu_err):
    """Fit residual = a + K * delta using weighted least squares."""
    w = 1.0 / mu_err**2
    W = np.sum(w)
    Wx = np.sum(w * delta)
    Wxx = np.sum(w * delta**2)
    Wy = np.sum(w * residuals)
    Wxy = np.sum(w * delta * residuals)
    det = W * Wxx - Wx**2

    a = (Wxx * Wy - Wx * Wxy) / det
    K = (W * Wxy - Wx * Wy) / det
    K_err = np.sqrt(W / det)

    pred = a + K * delta
    chi2 = np.sum(w * (residuals - pred)**2)

    return a, K, K_err, chi2
