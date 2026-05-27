"""
Full comparison: LCDM null vs EFT (w0,wa) vs Symm AT+B+C
Uses DES-SN5YR raw SALT2 (mB,x1,c from metadata) + full inverse covariance.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp, quad
from scipy.optimize import minimize
import os

c_km = 299792.458
D0 = 0.30; Neff = 3.046; H0_fid = 68.0
ALPHA_SALT = 0.146; BETA_SALT = 3.12
ombh2_val = 0.0224; R_c = 3*ombh2_val/(4*2.47e-5)

# Symmetrization
ALPHA = 0.69; A_init = ALPHA/np.sqrt(2)
K_AT = 0.45; K_B = 0.007; K_C = -0.018

# ============================================================
# Step 1: Get HD order CIDs (for inv_cov alignment)
# ============================================================
print('Loading HD order...')
hd_order = []
with open('03_观测数据/des_sn5yr_hd.csv') as f:
    for line in f:
        if line.strip().startswith('SN:'):
            hd_order.append(line.strip().split()[1])
N = len(hd_order)

# ============================================================
# Step 2: Load metadata values, key by CID
# ============================================================
print('Loading metadata...')
meta = {}
vn = None; ih = None
with open('DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        parts = line.split()
        if parts[0] == 'VARNAMES:':
            vn = parts[1:]; ih = {h:i for i,h in enumerate(vn)}
            continue
        if parts[0].startswith('SN:') and ih is not None:
            vals = parts[1:]
            if len(vals) < len(vn): continue
            try:
                cid = vals[ih['CID']]
                z = float(vals[ih['zHD']])
                mB = float(vals[ih['mB']])
                x1 = float(vals[ih['x1']])
                c = float(vals[ih['c']])
                host = float(vals[ih['HOST_LOGMASS']])
                mu_err = float(vals[ih['MUERR']])
                mu_hd = float(vals[ih['MU']])
                if z > 0.001 and mu_err > 0:
                    meta[cid] = (z, mB, x1, c, host, mu_err, mu_hd)
            except: continue
print(f'  {len(meta)} SNe in metadata')

# ============================================================
# Step 3: Align to HD order
# ============================================================
z_des = np.zeros(N); mu_tripp = np.zeros(N); mu_hd = np.zeros(N)
host_mass = np.zeros(N); err_des = np.zeros(N)
for i, cid in enumerate(hd_order):
    z_des[i], mB, x1, c_val, host_mass[i], err_des[i], mu_hd[i] = meta[cid]
    mu_tripp[i] = mB + ALPHA_SALT*x1 - BETA_SALT*c_val

# ============================================================
# Step 4: Load inverse covariance
# ============================================================
inv_cov_sn = np.load('03_观测数据/des_sn5yr_inv_cov.npy')
C_sn = inv_cov_sn.sum()
inv_cov_sum_rows = inv_cov_sn.sum(axis=0)
print(f'  Inv cov: {inv_cov_sn.shape}, C={C_sn:.1f}')

# ============================================================
# Step 5: Load BAO
# ============================================================
bao_data = []
with open('03_观测数据/desi_y1_mean.txt') as f:
    for line in f:
        if line.startswith('#'): continue
        parts = line.split()
        if len(parts) == 3:
            bao_data.append((float(parts[0]), float(parts[1]), parts[2]))
bao_cov = np.loadtxt('03_观测数据/BAO-.txt')
bao_inv = np.linalg.inv(bao_cov)
bao_z = np.array([d[0] for d in bao_data])
bao_val = np.array([d[1] for d in bao_data])
bao_type = [d[2] for d in bao_data]
N_bao = len(bao_data)

# ============================================================
# Step 6: A-field & features
# ============================================================
print('Computing AT, B, C...')
def solve_A_global():
    Or = 2.47e-5/(H0_fid/100)**2*(1+0.2271*Neff); OL = 1-D0
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A = max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    sol = solve_ivp(rhs,(1000,0.001),[A_init],t_eval=np.linspace(1000,0.001,5000),
                    method='RK45',max_step=2.0,rtol=1e-9,atol=1e-12)
    return interp1d(sol.t[::-1],sol.y[0][::-1],fill_value='extrapolate')
A_g = solve_A_global()

def solve_A_host(z_form,z_obs):
    Or = 2.47e-5/(H0_fid/100)**2*(1+0.2271*Neff); OL = 1-D0
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A = max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    npts = max(int((z_form-z_obs)*100),50)
    sol = solve_ivp(rhs,(z_form,z_obs),[A_init],t_eval=np.linspace(z_form,z_obs,npts),
                    method='RK45',max_step=0.5,rtol=1e-10,atol=1e-13)
    return (sol.t,sol.y[0]) if sol.success and len(sol.y[0])>1 else (None,None)

def S_eff(A): A_v=max(min(float(A),1.0),1e-15); return (1-A_v)/A_v
def z_form_downsizing(logM): return np.clip(10**(0.72*(logM-10.0)+0.35),0.1,5.0)
logM_MW=10.5; logMh_MW=11.5+1.3*(logM_MW-10.0); z_form_MW=z_form_downsizing(logM_MW)

AT=np.zeros(N); B=np.zeros(N); C=np.zeros(N)
for i in range(N):
    zf_mw=max(z_form_MW,z_des[i]+0.01); za,Aa=solve_A_host(zf_mw,z_des[i])
    AT[i]=S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(A_g(z_des[i])))
    B[i]=(11.5+1.3*(host_mass[i]-10.0))-logMh_MW
    zf_h=max(z_form_downsizing(host_mass[i]),z_des[i]+0.01); C[i]=1.0/max(zf_h,0.1)

# ============================================================
# Step 7: Cosmology
# ============================================================
z_grid = np.linspace(0.001, max(z_des)*1.1, 600)

def make_mu_interp(w0, wa):
    Or = 2.47e-5/(H0_fid/100)**2*(1+0.2271*Neff); Ok = 1-D0-Or
    rde = (1+z_grid)**(3*(1+w0+wa)) * np.exp(-3*wa*z_grid/(1+z_grid))
    E = np.sqrt(D0*(1+z_grid)**3 + Or*(1+z_grid)**4 + Ok*rde)
    dc = np.cumsum(1.0/E)*(z_grid[1]-z_grid[0])*c_km/H0_fid
    mu = 5*np.log10(np.maximum(dc*(1+z_grid),1e-10))+25
    return interp1d(z_grid, mu, fill_value='extrapolate')

def r_s(w0, wa):
    Or = 2.47e-5/(H0_fid/100)**2*(1+0.2271*Neff); Ok = 1-D0-Or
    def E_fn(z):
        rde = (1+z)**(3*(1+w0+wa))*np.exp(-3*wa*z/(1+z))
        return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+Ok*rde)
    val,_ = quad(lambda z:1.0/(np.sqrt(3*(1+R_c/(1+z)))*E_fn(z)),1060,1e6,limit=300)
    return c_km/H0_fid*val

def bao_pred(w0, wa, rs_val=None):
    if rs_val is None: rs_val = r_s(w0, wa)
    pred = np.zeros(N_bao)
    for i,z in enumerate(bao_z):
        dc,_ = quad(lambda zp: 1.0/make_mu_interp(w0,wa)._E(zp), 0.001, z, limit=200)
        dc *= c_km/H0_fid
        DH = c_km/(H0_fid*make_mu_interp(w0,wa)._E(z))
        if bao_type[i]=='DM_over_rs': pred[i]=dc/rs_val
        elif bao_type[i]=='DH_over_rs': pred[i]=DH/rs_val
        else: pred[i]=(z*dc**2*DH)**(1./3.)/rs_val
    return pred

# Actually, E(z) reconstruction:
def E_at_z(z, w0, wa):
    Or = 2.47e-5/(H0_fid/100)**2*(1+0.2271*Neff); Ok = 1-D0-Or
    rde = (1+z)**(3*(1+w0+wa))*np.exp(-3*wa*z/(1+z))
    return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+Ok*rde)

def bao_pred_fast(w0, wa, rs_val=None):
    if rs_val is None: rs_val = r_s(w0, wa)
    pred = np.zeros(N_bao)
    for i,z in enumerate(bao_z):
        dc,_ = quad(lambda zp: 1.0/E_at_z(zp,w0,wa), 0.001, z, limit=200)
        dc *= c_km/H0_fid
        DH = c_km/(H0_fid*E_at_z(z,w0,wa))
        if bao_type[i]=='DM_over_rs': pred[i]=dc/rs_val
        elif bao_type[i]=='DH_over_rs': pred[i]=DH/rs_val
        else: pred[i]=(z*dc**2*DH)**(1./3.)/rs_val
    return pred

# ============================================================
# Step 8: Full cov chi2
# ============================================================
def chi2_sn_full(residuals):
    chit2 = residuals @ inv_cov_sn @ residuals
    B_val = np.dot(residuals, inv_cov_sum_rows)
    return chit2 - B_val**2/C_sn

def chi2_bao_full(w0, wa, rs_val=None):
    pred = bao_pred_fast(w0, wa, rs_val)
    d = pred - bao_val
    return float(d @ bao_inv @ d)

# Baseline: LCDM distance moduli for SALT2 residuals
mu_lcdm = make_mu_interp(-1, 0)(z_des)

# SALT2 residuals (raw, using metdata mB/x1/c)
res_salt2_null = mu_tripp - mu_lcdm

# ============================================================
# Step 9: Compute all models
# ============================================================
print('\n' + '='*70)
print('FULL COMPARISON: LCDM null vs EFT vs Symm')
print('DES-SN5YR raw SALT2 + full inv_cov + DESI Y1 BAO')
print('='*70)

# LCDM null (SN only, using SALT2 raw)
chi2_null_sn = chi2_sn_full(res_salt2_null)
rs_null = r_s(-1, 0)
chi2_null_bao = chi2_bao_full(-1, 0, rs_null)
print(f'\n  LCDM null: SN={chi2_null_sn:.1f}  BAO={chi2_null_bao:.1f}  Total={chi2_null_sn+chi2_null_bao:.1f}')

# LCDM null with HD MU (for comparison)
res_hd_null = mu_hd - mu_lcdm
chi2_hd_null = chi2_sn_full(res_hd_null)
print(f'  LCDM null (HD MU): SN={chi2_hd_null:.1f}')

# EFT: optimize w0, wa for SN only (then add BAO)
print('\n  --- EFT optimization ---')
def neg_lnlike_sn(theta):
    w0, wa = theta
    if w0 < -3 or w0 > 1 or wa < -5 or wa > 5: return 1e10
    mu_int = make_mu_interp(w0, wa)
    return 0.5 * chi2_sn_full(mu_tripp - mu_int(z_des))

best = np.inf; best_theta = None
for w0_i, wa_i in [(-1,0), (-0.9,-0.5), (-1.1,0.5), (-1.2,1), (-0.8,-1)]:
    r = minimize(neg_lnlike_sn, [w0_i, wa_i], method='Nelder-Mead',
                 options={'maxiter':2000, 'xatol':1e-5})
    if r.fun < best: best = r.fun; best_theta = r.x

w0_eft, wa_eft = best_theta
mu_eft = make_mu_interp(w0_eft, wa_eft)(z_des)
chi2_eft_sn = chi2_sn_full(mu_tripp - mu_eft)
rs_eft = r_s(w0_eft, wa_eft)
chi2_eft_bao = chi2_bao_full(w0_eft, wa_eft, rs_eft)
print(f'  EFT best-fit: w0={w0_eft:.4f}, wa={wa_eft:.4f}')
print(f'  EFT: SN={chi2_eft_sn:.1f}  BAO={chi2_eft_bao:.1f}  Total={chi2_eft_sn+chi2_eft_bao:.1f}')

# Symm AT+B+C
corr = K_AT*AT + K_B*B + K_C*C
res_symm = res_salt2_null + corr
chi2_symm_sn = chi2_sn_full(res_symm)
print(f'\n  Symm AT+B+C (derived): SN={chi2_symm_sn:.1f}  BAO={chi2_null_bao:.1f}  Total={chi2_symm_sn+chi2_null_bao:.1f}')

# Symm optimized K (for curiosity)
def chi2_symm_opt(p):
    return chi2_sn_full(res_salt2_null + p[0]*AT + p[1]*B + p[2]*C)
r_opt = minimize(chi2_symm_opt, [K_AT, K_B, K_C], method='Nelder-Mead',
                 options={'maxiter':2000})
K_opt = r_opt.x; chi2_symm_opt = r_opt.fun
print(f'  Symm optimized: K=({K_opt[0]:.4f},{K_opt[1]:.4f},{K_opt[2]:.4f}), SN={chi2_symm_opt:.1f}')

# ============================================================
# Summary table
# ============================================================
print('\n' + '='*70)
print('SUMMARY: Raw SALT2 + Full Covariance')
print('='*70)
lnN_sn = np.log(N); lnN_bao = np.log(N_bao)
print(f'  {"Model":<25} {"SN":>8} {"BAO":>8} {"Total":>8} {"Npar":>5} {"BIC":>8}')
print(f'  {"-"*65}')
bic_null = chi2_null_sn + chi2_null_bao
npar_eft = 2; bic_eft = chi2_eft_sn + chi2_eft_bao + npar_eft*(lnN_sn+lnN_bao)
npar_symm = 0; bic_symm = chi2_symm_sn + chi2_null_bao
print(f'  {"LCDM null":<25} {chi2_null_sn:>8.1f} {chi2_null_bao:>8.1f} {chi2_null_sn+chi2_null_bao:>8.1f} {0:>5} {bic_null:>8.1f}')
print(f'  {"LCDM+EFT (w0,wa)":<25} {chi2_eft_sn:>8.1f} {chi2_eft_bao:>8.1f} {chi2_eft_sn+chi2_eft_bao:>8.1f} {npar_eft:>5} {bic_eft:>8.1f}')
print(f'  {"Symm AT+B+C":<25} {chi2_symm_sn:>8.1f} {chi2_null_bao:>8.1f} {chi2_symm_sn+chi2_null_bao:>8.1f} {npar_symm:>5} {bic_symm:>8.1f}')
print()
print(f'  Dchi2 EFT vs Null:  {chi2_null_sn+chi2_null_bao-(chi2_eft_sn+chi2_eft_bao):+.1f}')
print(f'  Dchi2 Symm vs Null: {chi2_null_sn-chi2_symm_sn:+.1f} (SN only, BAO same)')
print(f'  DBIC  Symm vs EFT:  {bic_eft-bic_symm:.1f} (positive = Symm wins)')

# Mass step
w_diag = 1.0/err_des**2
m_hi = host_mass >= 10.0; m_lo = host_mass < 10.0
step_salt2_null = (np.average(res_salt2_null[m_hi],weights=w_diag[m_hi]) -
                   np.average(res_salt2_null[m_lo],weights=w_diag[m_lo]))
step_symm = (np.average(res_symm[m_hi],weights=w_diag[m_hi]) -
             np.average(res_symm[m_lo],weights=w_diag[m_lo]))
step_hd_null = (np.average(res_hd_null[m_hi],weights=w_diag[m_hi]) -
                np.average(res_hd_null[m_lo],weights=w_diag[m_lo]))
print(f'\n  Mass step (diagonal weighted):')
print(f'    Raw SALT2 null: {step_salt2_null:+.4f}')
print(f'    HD MU null:     {step_hd_null:+.4f}')
print(f'    Symm corrected:  {step_symm:+.4f}')
