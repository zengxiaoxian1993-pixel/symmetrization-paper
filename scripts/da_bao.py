"""
Coupled D-A ODE system for BAO computation.
Big Bang phase (z > 1000): dD/dz = f(D)·D/((1+z)·H)
Evolution phase (z < 1000): coupled dD/dz, dA/dz
Computes full H(z), r_s, and BAO chi2.
"""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import interp1d

c_km = 299792.458; Neff = 3.046
ombh2 = 0.0224; R_c = 3*ombh2/(4*2.47e-5)
# Symm parameters
ALPHA = 0.69; D0 = 0.30; BETA = 1.5; GAMMA = 1.0; S = 0.80
A_init = ALPHA/np.sqrt(2)  # 0.4879
H0_param = 66.0  # parameter H0

# We solve equations in dimensionless form E(z) = H(z)/H0_param
# Then H(z) = H0_param * E(z)

# ============================================================
# Big Bang phase: z > Z_TRANS = 1000
# dD/dz = f(D)·D / ((1+z)·E)   where f(D) = (D0/D)^ALPHA
# E² = D0·(1+z)³·f(D) + Ωr·(1+z)⁴ + (1-D0)·Λ(D)
# Λ(D) = 1 + BETA·ln(D/D0)
# ============================================================
Z_TRANS = 1000.0

def solve_bb_phase(z_start, D_start, z_end):
    """Solve Big Bang phase ODE backwards (dz < 0)."""
    h0 = H0_param/100
    Or = 2.47e-5/h0**2*(1+0.2271*Neff)
    OL = 1 - D0

    def Lambda_bb(Dv):
        return 1 + BETA*np.log(np.maximum(Dv/D0, 1e-10))

    def f_D(Dv):
        return (D0/np.maximum(Dv, 1e-15))**ALPHA

    def E_sq_bb(z, Dv):
        return D0*(1+z)**3*f_D(Dv) + Or*(1+z)**4 + OL*Lambda_bb(Dv)

    def rhs(z, y):
        Dv = y[0]
        E = np.sqrt(max(E_sq_bb(z, Dv), 1e-15))
        dDdz = Lambda_bb(Dv)*Dv/((1+z)*E)
        return [dDdz]

    # Integrate from z_start to z_end (z_end > z_start for backwards in time)
    sol = solve_ivp(rhs, (z_start, z_end), [D_start],
                    t_eval=np.linspace(z_start, z_end, 2000),
                    method='RK45', rtol=1e-10, atol=1e-12, max_step=10.0)
    return sol.t, sol.y[0], E_sq_bb(sol.t, sol.y[0])

# ============================================================
# Evolution phase: z < Z_TRANS
# Λ(D) = 1 + BETA*((D/D0)^GAMMA - 1)
# dD/dz = [Λ(D)·D - 2SA(1-A)] / ((1+z)·E)
# dA/dz = -Λ(D)·A(1-A) / ((1+z)·E)
# E² = D0·(1+z)³ + Ωr·(1+z)⁴ + (1-D0)·Λ(D)
# ============================================================
def solve_evol_phase(z_start, D_start, A_start, z_end=0.001):
    """Solve evolution phase forwards (dz < 0)."""
    h0 = H0_param/100
    Or = 2.47e-5/h0**2*(1+0.2271*Neff)
    OL = 1 - D0

    def Lambda_ev(Dv):
        return 1 + BETA*((np.maximum(Dv/D0, 1e-15))**GAMMA - 1)

    def E_sq_ev(z, Dv):
        return D0*(1+z)**3 + Or*(1+z)**4 + OL*Lambda_ev(Dv)

    def rhs(z, y):
        Dv, Av = y[0], y[1]
        Av_clip = np.maximum(np.minimum(Av, 1.0), 1e-15)
        Lam = Lambda_ev(Dv)
        E = np.sqrt(max(E_sq_ev(z, Dv), 1e-15))
        dDdz = (Lam*Dv - 2*S*Av_clip*(1-Av_clip))/((1+z)*E)
        dAdz = -Lam*Av_clip*(1-Av_clip)/((1+z)*E)
        return [dDdz, dAdz]

    sol = solve_ivp(rhs, (z_start, z_end), [D_start, A_start],
                    t_eval=np.linspace(z_start, z_end, 3000),
                    method='RK45', rtol=1e-10, atol=1e-12, max_step=2.0)
    return sol.t, sol.y[0], sol.y[1], E_sq_ev(sol.t, sol.y[0])

# ============================================================
# Solve full system
# ============================================================
print('Solving coupled D-A system...')

# 1. Solve BB phase from z=1000 to z=10^6
# At z=1000, D ≈ D0 (from table: D/D0 = 1.000)
D_at_trans = D0 * 1.0  # D ≈ D0 at z=1000
z_bb, D_bb, E2_bb = solve_bb_phase(Z_TRANS, D_at_trans, 1e6)
print(f'  BB phase: z=[{z_bb[0]:.0f},{z_bb[-1]:.0f}], D/D0=[{D_bb[0]/D0:.4f},{D_bb[-1]/D0:.4f}]')

# 2. Solve evolution phase from z=1000 to z=0
A_at_trans = A_init
z_ev, D_ev, A_ev, E2_ev = solve_evol_phase(Z_TRANS, D_bb[0], A_at_trans, 0.001)
print(f'  Evol phase: z=[{z_ev[0]:.1f},{z_ev[-1]:.4f}]')
print(f'  D(0)/D0={D_ev[-1]/D0:.4f}, A(0)={A_ev[-1]:.4f}')
print(f'  E(0)={np.sqrt(E2_ev[-1]):.4f}')

# Build full E(z) interpolator
z_full = np.concatenate([z_ev, z_bb[1:]])
E2_full = np.concatenate([E2_ev, E2_bb[1:]])
E_interp = interp1d(z_full, np.sqrt(E2_full), fill_value='extrapolate')

# ============================================================
# Compute r_s (sound horizon at drag epoch)
# ============================================================
print('\nComputing r_s...')
# Drag epoch z ~ 1060
def integrand_rs(z):
    return 1.0/(np.sqrt(3*(1+R_c/(1+z)))*E_interp(z))

rs_val, _ = quad(integrand_rs, 1060, 1e6, limit=500)
rs_val *= c_km/H0_param
print(f'  r_s = {rs_val:.2f} Mpc (Planck LCDM: 147.09)')

# ============================================================
# Load BAO data and compute chi2
# ============================================================
print('Computing BAO chi2...')
bao_data = []
with open('03_观测数据/desi_y1_mean.txt') as f:
    for line in f:
        if line.startswith('#'): continue
        p = line.split()
        if len(p) == 3: bao_data.append((float(p[0]), float(p[1]), p[2]))
bao_cov = np.loadtxt('03_观测数据/BAO-.txt')
bao_inv = np.linalg.inv(bao_cov)
bao_z = np.array([d[0] for d in bao_data])
bao_val = np.array([d[1] for d in bao_data])
bao_type = [d[2] for d in bao_data]

# Compute BAO predictions
pred = np.zeros(len(bao_z))
for i, z in enumerate(bao_z):
    # Comoving distance
    zf = np.linspace(0.001, z, 500)
    E_arr = E_interp(zf)
    dc = np.trapezoid(c_km/(E_arr*H0_param), zf)
    DH = c_km/(H0_param*E_interp(z))
    if bao_type[i] == 'DM_over_rs':
        pred[i] = dc/rs_val
    elif bao_type[i] == 'DH_over_rs':
        pred[i] = DH/rs_val
    else:  # DV_over_rs
        DV = (z*dc**2*DH)**(1./3.)
        pred[i] = DV/rs_val

d = pred - bao_val
chi2 = float(d @ bao_inv @ d)

# ============================================================
# Compare with LCDM
# ============================================================
# Standard LCDM: Planck (Om=0.315, H0=67.4)
def E_lcdm_planck(z):
    h=67.4/100; Or=2.47e-5/h**2*(1+0.2271*Neff); Om=0.315; Ok=1-Om-Or
    return np.sqrt(Om*(1+z)**3+Or*(1+z)**4+Ok)

def r_s_lcdm():
    val,_ = quad(lambda z:1.0/(np.sqrt(3*(1+R_c/(1+z)))*E_lcdm_planck(z)),1060,1e6,limit=300)
    return c_km/67.4*val

rs_pl = r_s_lcdm()
pred_pl = np.zeros(len(bao_z))
for i, z in enumerate(bao_z):
    dc,_ = quad(lambda zp:1.0/E_lcdm_planck(zp),0.001,z,limit=200); dc*=c_km/67.4
    DH=c_km/(67.4*E_lcdm_planck(z))
    if bao_type[i]=='DM_over_rs': pred_pl[i]=dc/rs_pl
    elif bao_type[i]=='DH_over_rs': pred_pl[i]=DH/rs_pl
    else: pred_pl[i]=(z*dc**2*DH)**(1./3.)/rs_pl
chi2_pl = float((pred_pl-bao_val)@bao_inv@(pred_pl-bao_val))

# D0-LCDM (for comparison)
def E_d0(z):
    h=68/100; Or=2.47e-5/h**2*(1+0.2271*Neff)
    return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+(1-D0-Or))
def r_s_d0():
    val,_=quad(lambda z:1.0/(np.sqrt(3*(1+R_c/(1+z)))*E_d0(z)),1060,1e6,limit=300)
    return c_km/68*val
rs_d0v = r_s_d0()
pred_d0 = np.zeros(len(bao_z))
for i,z in enumerate(bao_z):
    dc,_=quad(lambda zp:1.0/E_d0(zp),0.001,z,limit=200); dc*=c_km/68
    DH=c_km/(68*E_d0(z))
    if bao_type[i]=='DM_over_rs': pred_d0[i]=dc/rs_d0v
    elif bao_type[i]=='DH_over_rs': pred_d0[i]=DH/rs_d0v
    else: pred_d0[i]=(z*dc**2*DH)**(1./3.)/rs_d0v
chi2_d0 = float((pred_d0-bao_val)@bao_inv@(pred_d0-bao_val))

# ============================================================
# Print
# ============================================================
print('\n' + '='*60)
print('BAO CHI2: Coupled D-A vs LCDM')
print('='*60)
print(f'  Planck LCDM (Om=0.315,H0=67.4): rs={rs_pl:.1f}, chi2={chi2_pl:.1f}')
print(f'  D0-LCDM    (D0=0.30, H0=68):    rs={rs_d0v:.1f}, chi2={chi2_d0:.1f}')
print(f'  Coupled D-A (alpha=0.69,S=0.80): rs={rs_val:.1f}, chi2={chi2:.1f}')
print()
print(f'  Dchi2(DA vs Planck): {chi2_pl-chi2:.1f}')
print(f'  Dchi2(DA vs D0-LCDM): {chi2_d0-chi2:.1f}')

# Point-by-point
print(f'\n  {"z":>6} {"type":>12} {"obs":>8} {"D-A_pred":>8} {"Planck_pred":>8} {"D0_pred":>8}')
for i in range(len(bao_z)):
    print(f'  {bao_z[i]:>6.3f} {bao_type[i]:>12} {bao_val[i]:>8.3f} {pred[i]:>8.3f} {pred_pl[i]:>8.3f} {pred_d0[i]:>8.3f}')
