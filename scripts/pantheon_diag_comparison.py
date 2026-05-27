"""
Pantheon+ raw mB + diagonal weights (no pre-correction).
LCDM null vs EFT (w0,wa) joint SN+BAO vs Symm AT+B+C.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp, quad
from scipy.optimize import minimize

c_km = 299792.458
D0 = 0.30; Neff = 3.046; H0_fid = 68.0
ALPHA_SALT = 0.146; BETA_SALT = 3.12
ombh2_val = 0.0224; R_c = 3*ombh2_val/(4*2.47e-5)

# Symm derived constants
ALPHA_SYM = 0.69; A_init = ALPHA_SYM/np.sqrt(2)
K_AT = 0.45; K_B = 0.007; K_C = -0.018

# ============================================================
# Load Pantheon+ (raw mB)
# ============================================================
print('Loading Pantheon+...')
data = []
with open('03_观测数据/pantheon_plus.dat') as f:
    header = f.readline().split()
    ih = {h: i for i, h in enumerate(header)}
    for line in f:
        parts = line.split()
        try:
            z = float(parts[ih['zHD']])
            mB = float(parts[ih['mB']])  # RAW
            x1 = float(parts[ih['x1']]); c = float(parts[ih['c']])
            host = float(parts[ih['HOST_LOGMASS']])
            mu_err = float(parts[ih['MU_SH0ES_ERR_DIAG']])
            if z > 0.01 and host > 5 and mu_err > 0 and mu_err < 2:
                data.append((z, mB, x1, c, host, mu_err))
        except: continue
data = np.array(data)
z_pan = data[:, 0]; mB = data[:, 1]; x1 = data[:, 2]; c = data[:, 3]
host_pan = data[:, 4]; err_pan = data[:, 5]
N_pan = len(z_pan)
w_pan = 1.0 / err_pan**2
mu_tripp = mB + ALPHA_SALT * x1 - BETA_SALT * c
print(f'  {N_pan} SNe, z=[{z_pan.min():.3f},{z_pan.max():.3f}]')

# ============================================================
# Load BAO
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
# A-field & Symm features
# ============================================================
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

print('Computing AT, B, C...')
AT=np.zeros(N_pan); B=np.zeros(N_pan); C=np.zeros(N_pan)
for i in range(N_pan):
    zf_mw=max(z_form_MW,z_pan[i]+0.01); za,Aa=solve_A_host(zf_mw,z_pan[i])
    AT[i]=S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(A_g(z_pan[i])))
    B[i]=(11.5+1.3*(host_pan[i]-10.0))-logMh_MW
    zf_h=max(z_form_downsizing(host_pan[i]),z_pan[i]+0.01); C[i]=1.0/max(zf_h,0.1)

# ============================================================
# Cosmology
# ============================================================
z_grid = np.linspace(0.001, max(z_pan)*1.1, 600)

def make_mu_interp(w0, wa):
    Or = 2.47e-5/(H0_fid/100)**2*(1+0.2271*Neff); Ok = 1-D0-Or
    rde = (1+z_grid)**(3*(1+w0+wa))*np.exp(-3*wa*z_grid/(1+z_grid))
    E = np.sqrt(D0*(1+z_grid)**3+Or*(1+z_grid)**4+Ok*rde)
    dc = np.cumsum(1.0/E)*(z_grid[1]-z_grid[0])*c_km/H0_fid
    mu = 5*np.log10(np.maximum(dc*(1+z_grid),1e-10))+25
    return interp1d(z_grid, mu, fill_value='extrapolate')

def E_at_z(z, w0, wa):
    Or = 2.47e-5/(H0_fid/100)**2*(1+0.2271*Neff); Ok = 1-D0-Or
    rde = (1+z)**(3*(1+w0+wa))*np.exp(-3*wa*z/(1+z))
    return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+Ok*rde)

def r_s(w0, wa):
    val,_ = quad(lambda z:1.0/(np.sqrt(3*(1+R_c/(1+z)))*E_at_z(z,w0,wa)),1060,1e6,limit=300)
    return c_km/H0_fid*val

def bao_pred(w0, wa, rs_val=None):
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

# LCDM mu
mu_lcdm = make_mu_interp(-1, 0)(z_pan)
res_null = mu_tripp - mu_lcdm

# ============================================================
# Diagonal chi2 (M_abs marginalized)
# ============================================================
def chi2_diag(res, wt=w_pan):
    W=wt.sum(); Wd=np.sum(wt*res); Wdd=np.sum(wt*res**2)
    return Wdd - Wd**2/W

def chi2_bao(w0, wa):
    pred = bao_pred(w0, wa)
    d = pred - bao_val
    return float(d @ bao_inv @ d)

# ============================================================
# Compute
# ============================================================
print('\n' + '='*65)
print('PANTHEON+ raw mB + DIAGONAL WEIGHTS')
print('='*65)

# Null
chi2_null_sn = chi2_diag(res_null)
rs_null = r_s(-1, 0)
chi2_null_bao = chi2_bao(-1, 0)
print(f'\n  LCDM null: SN={chi2_null_sn:.1f}  BAO={chi2_null_bao:.1f}  Total={chi2_null_sn+chi2_null_bao:.1f}')

# Symm
corr_symm = K_AT*AT + K_B*B + K_C*C
chi2_symm_sn = chi2_diag(res_null + corr_symm)
print(f'  Symm AT+B+C: SN={chi2_symm_sn:.1f}  Dchi2={chi2_null_sn-chi2_symm_sn:+.1f}')

# Symm with BAO effects from K_AT (Galactic coupling)
# K_AT=0.45 shifts distances → modifies mu_pred → affects BAO
# Symm's BAO uses different H0 but same background
print(f'  Symm BAO: same as null LCDM background = {chi2_null_bao:.1f}')

# EFT joint SN+BAO
print('\n  --- EFT joint SN+BAO fit ---')
def joint_chi2(theta):
    w0, wa = theta
    if w0 < -3 or w0 > 1 or wa < -5 or wa > 5: return 1e10
    mu_int = make_mu_interp(w0, wa)
    c2_sn = chi2_diag(mu_tripp - mu_int(z_pan))
    c2_bao = chi2_bao(w0, wa)
    return c2_sn + c2_bao

best = np.inf; best_theta = None
for w0_i, wa_i in [(-1,0), (-0.95,-0.2), (-1.05,0.2), (-0.9,-0.5), (-1.1,0.5)]:
    r = minimize(joint_chi2, [w0_i, wa_i], method='Nelder-Mead',
                 options={'maxiter':2000,'xatol':1e-5})
    if r.fun < best: best = r.fun; best_theta = r.x

w0_eft, wa_eft = best_theta
c2_eft_sn = chi2_diag(mu_tripp - make_mu_interp(w0_eft, wa_eft)(z_pan))
c2_eft_bao = chi2_bao(w0_eft, wa_eft)
print(f'  Best-fit: w0={w0_eft:.4f}, wa={wa_eft:.4f}')
print(f'  EFT: SN={c2_eft_sn:.1f}  BAO={c2_eft_bao:.1f}  Total={c2_eft_sn+c2_eft_bao:.1f}')

# ============================================================
# Summary
# ============================================================
lnN_tot = np.log(N_pan + N_bao)
print('\n' + '='*65)
print('SUMMARY')
print('='*65)
print(f'  {"Model":<28} {"SN":>8} {"BAO":>8} {"Total":>8} {"Npar":>5} {"BIC":>8}')
print(f'  {"-"*60}')
bic_null = chi2_null_sn + chi2_null_bao
c2_eft_sn_ba = chi2_null_sn  # placeholder
c2_eft_total = c2_eft_sn + c2_eft_bao
bic_eft = c2_eft_total + 2*lnN_tot
bic_symm = chi2_symm_sn + chi2_null_bao
print(f'  {"LCDM null":<28} {chi2_null_sn:>8.1f} {chi2_null_bao:>8.1f} {chi2_null_sn+chi2_null_bao:>8.1f} {0:>5} {bic_null:>8.1f}')
print(f'  {"EFT (w0,wa) joint":<28} {c2_eft_sn:>8.1f} {c2_eft_bao:>8.1f} {c2_eft_total:>8.1f} {2:>5} {bic_eft:>8.1f}')
print(f'  {"Symm AT+B+C (derived)":<28} {chi2_symm_sn:>8.1f} {chi2_null_bao:>8.1f} {chi2_symm_sn+chi2_null_bao:>8.1f} {0:>5} {bic_symm:>8.1f}')
print()

dchi2_eft_sn = chi2_null_sn - c2_eft_sn
dchi2_eft_bao = chi2_null_bao - c2_eft_bao
dchi2_symm_sn = chi2_null_sn - chi2_symm_sn
print(f'  Dchi2 EFT  vs Null (SN):  {dchi2_eft_sn:+.1f}')
print(f'  Dchi2 EFT  vs Null (BAO): {dchi2_eft_bao:+.1f}')
print(f'  Dchi2 EFT  vs Null (total): {(chi2_null_sn+chi2_null_bao)-c2_eft_total:+.1f}')
print(f'  Dchi2 Symm vs Null (SN):  {dchi2_symm_sn:+.1f}')
print(f'  DBIC  Symm vs EFT: {bic_eft-bic_symm:.1f} (positive = Symm wins)')

# Mass step
m_hi=host_pan>=10; m_lo=host_pan<10
step_null = (np.average(res_null[m_hi],weights=w_pan[m_hi])-
             np.average(res_null[m_lo],weights=w_pan[m_lo]))
step_symm = (np.average((res_null+corr_symm)[m_hi],weights=w_pan[m_hi])-
             np.average((res_null+corr_symm)[m_lo],weights=w_pan[m_lo]))
print(f'\n  Mass step: {step_null:+.4f} → {step_symm:+.4f}')
print(f'  EFT: w0={w0_eft:.4f}, wa={wa_eft:.4f}')
