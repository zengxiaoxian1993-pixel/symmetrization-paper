"""
DES raw SALT2 + STAT+SYS inverse covariance: match metadata to HD order by CID.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp, trapezoid
import os

c_km = 299792.458; Neff = 3.046; H0_FID = 67.4
ALPHA_SALT = 0.146; BETA_SALT = 3.12
ALPHA_SYM = 0.6898; A_init = ALPHA_SYM/np.sqrt(2)
D0 = 0.296
K_AT = 0.463; K_B = 0.007; K_C_DES = -0.018
de_symm = 0.6898

DES_DIR = r'C:\Users\Administrator\Desktop\DES-SN5YR-main\4_DISTANCES_COVMAT'

def S_eff(A):
    Av = max(min(float(A), 1.0), 1e-15); return (1-Av)/Av

def make_A_interp(de_term):
    h = H0_FID/100; Or = 2.47e-5/h**2*(1+0.2271*Neff)
    def H(z): return np.sqrt(D0*(1+z)**3 + Or*(1+z)**4 + de_term)
    def rhs(z, y):
        A = max(min(y[0], 1.0), 1e-15); return [-A*(1-A)/((1+z)*H(z))]
    sol = solve_ivp(rhs, (1000, 0.001), [A_init], t_eval=np.linspace(1000, 0.001, 5000),
                    method='RK45', max_step=2.0, rtol=1e-9, atol=1e-12)
    return interp1d(sol.t[::-1], sol.y[0][::-1], fill_value='extrapolate')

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

def chi2_marg(d, wt):
    W = wt.sum(); return np.sum(wt*d**2) - np.sum(wt*d)**2/W

def parse_csv(fpath):
    """Return list of dicts, one per row."""
    rows = []
    vn = None; ih = None
    with open(fpath) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            p = line.split()
            if p[0] == 'VARNAMES:':
                vn = p[1:]; ih = {h: i for i, h in enumerate(vn)}
                continue
            if ih is not None and len(p) > len(ih):
                # SN row: token 0='SN:', token 1=CID, then values
                cid = p[1]
                vals = p[1:]  # include CID as index 0, matches vn['CID']=0
                row = {'CID': cid}
                for k, idx in ih.items():
                    if idx < len(vals):
                        row[k] = vals[idx]
                rows.append(row)
    return rows, vn, ih

# ======== Load both files ========
print('Loading HD ...')
hd_rows, _, _ = parse_csv(os.path.join(DES_DIR, 'DES-Dovekie_HD.csv'))
print(f'  {len(hd_rows)} rows (HD order)')

print('Loading Metadata ...')
meta_rows, _, _ = parse_csv(os.path.join(DES_DIR, 'DES-Dovekie_Metadata.csv'))
print(f'  {len(meta_rows)} rows (metadata)')

# Build metadata dict by CID
meta_by_cid = {r['CID']: r for r in meta_rows}
print(f'  {len(meta_by_cid)} unique CIDs in metadata')

# Match HD order -> metadata
print('Matching by CID ...')
z_arr = []; mB_arr = []; x1_arr = []; c_arr = []
host_arr = []; muerr_arr = []; matched_idx = []
for i, hd_r in enumerate(hd_rows):
    cid = hd_r['CID']
    if cid in meta_by_cid:
        m = meta_by_cid[cid]
        z_arr.append(float(m['zHD']))
        mB_arr.append(float(m['mB']))
        x1_arr.append(float(m['x1']))
        c_arr.append(float(m['c']))
        host_arr.append(float(m['HOST_LOGMASS']))
        muerr_arr.append(float(m['MUERR']))
        matched_idx.append(i)

z_arr = np.array(z_arr)
muerr_arr = np.array(muerr_arr)
host_arr = np.array(host_arr)
N = len(z_arr)
print(f'  {N} SNe matched')

# SALT2 raw
mu_tripp = np.array(mB_arr) + ALPHA_SALT*np.array(x1_arr) - BETA_SALT*np.array(c_arr)

# ======== Load inverse covariance ========
print('Loading inverse covariance (STAT+SYS.npz)...')
npz = np.load(os.path.join(DES_DIR, 'STAT+SYS.npz'))
tri = npz['cov']
n_cov = int(npz['nsn'][0])
i_upper = np.triu_indices(n_cov)
inv_cov_full = np.zeros((n_cov, n_cov))
inv_cov_full[i_upper] = tri
inv_cov_full = inv_cov_full + inv_cov_full.T - np.diag(np.diag(inv_cov_full))

matched_idx = np.array(matched_idx)
inv_cov_sub = inv_cov_full[matched_idx][:, matched_idx]
print(f'  InvCov: {n_cov}x{n_cov} -> {N}x{N}')

C_inv = inv_cov_sub.sum()
inv_sum = inv_cov_sub.sum(axis=0)

def chi2_full(r):
    return r @ inv_cov_sub @ r - np.dot(r, inv_sum)**2 / C_inv

# ======== Compute ========
print(f'\n{"="*70}')
print(f'DES RAW SALT2 + INVERSE COVARIANCE (DE=0.6898, N={N})')
print(f'{"="*70}')

Ag = make_A_interp(de_symm)
print(f'  A(0)={Ag(0.0):.4f}, S_eff(0)={S_eff(Ag(0.0)):.4f}')

mu_cos = np.array([mu_cosmo(z, de_symm) for z in z_arr])
res_null = mu_tripp - mu_cos

# Diagonal
wd = 1.0/muerr_arr**2
c2_nd = chi2_marg(res_null, wd)
print(f'\n  Diagonal null: {c2_nd:.1f}')

# ATBC
h_ = H0_FID/100; Or_ = 2.47e-5/h_**2*(1+0.2271*Neff)
def solve_A_host(z_form, z_obs):
    def H(z): return np.sqrt(D0*(1+z)**3 + Or_*(1+z)**4 + de_symm)
    def rhs(z, y):
        A = max(min(y[0], 1.0), 1e-15); return [-A*(1-A)/((1+z)*H(z))]
    npts = max(int((z_form - z_obs)*100), 50)
    sol = solve_ivp(rhs, (z_form, z_obs), [A_init],
                    t_eval=np.linspace(z_form, z_obs, npts),
                    method='RK45', max_step=0.5, rtol=1e-10, atol=1e-13)
    return (sol.t, sol.y[0]) if sol.success and len(sol.y[0])>1 else (None,None)

print('  Computing ATBC...')
ATd = []; Bd = []; Cd = []
for i in range(N):
    zf_mw = max(z_form_MW, z_arr[i]+0.01)
    za, Aa = solve_A_host(zf_mw, z_arr[i])
    ATd.append(S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(Ag(z_arr[i]))))
    Bd.append((11.5+1.3*(host_arr[i]-10.0))-logMh_MW)
    zf_h = max(z_form_downsizing(host_arr[i]), z_arr[i]+0.01)
    Cd.append(1.0/max(zf_h,0.1))

ATd = np.array(ATd); Bd = np.array(Bd); Cd = np.array(Cd)
corr = K_AT*ATd + K_B*Bd + K_C_DES*Cd

c2_sd = chi2_marg(res_null + corr, wd)
print(f'  Diagonal Symm: {c2_sd:.1f}, Dchi2={c2_nd-c2_sd:.1f}')

# Full cov
c2_nf = chi2_full(res_null)
c2_sf = chi2_full(res_null + corr)
print(f'\n  FullCov null: {c2_nf:.1f}')
print(f'  FullCov Symm: {c2_sf:.1f}, Dchi2={c2_nf-c2_sf:.1f}')

# Mass step
m_hi = host_arr >= 10.0; m_lo = host_arr < 10.0
step_n = (np.average(res_null[m_hi], weights=wd[m_hi]) -
          np.average(res_null[m_lo], weights=wd[m_lo]))
step_s = (np.average((res_null+corr)[m_hi], weights=wd[m_hi]) -
          np.average((res_null+corr)[m_lo], weights=wd[m_lo]))
print(f'\n  Mass step: {step_n:+.4f} -> {step_s:+.4f}')

# Component breakdown
c2_at = chi2_marg(res_null + K_AT*ATd, wd)
c2_b  = chi2_marg(res_null + K_B*Bd, wd)
c2_c  = chi2_marg(res_null + K_C_DES*Cd, wd)
tot_d = max(c2_nd - c2_sd, 1)
print(f'\n  Diagonal breakdown (total Dchi2={tot_d:.1f}):')
print(f'    AT: Dchi2={c2_nd-c2_at:.1f} ({100*(c2_nd-c2_at)/tot_d:.0f}%)')
print(f'    B:  Dchi2={c2_nd-c2_b:.1f} ({100*(c2_nd-c2_b)/tot_d:.0f}%)')
print(f'    C:  Dchi2={c2_nd-c2_c:.1f} ({100*(c2_nd-c2_c)/tot_d:.0f}%)')

c2_at_f = chi2_full(res_null + K_AT*ATd)
c2_b_f  = chi2_full(res_null + K_B*Bd)
c2_c_f  = chi2_full(res_null + K_C_DES*Cd)
tot_f = max(c2_nf - c2_sf, 1)
print(f'\n  FullCov breakdown (total Dchi2={tot_f:.1f}):')
print(f'    AT: Dchi2={c2_nf-c2_at_f:.1f} ({100*(c2_nf-c2_at_f)/tot_f:.0f}%)')
print(f'    B:  Dchi2={c2_nf-c2_b_f:.1f} ({100*(c2_nf-c2_b_f)/tot_f:.0f}%)')
print(f'    C:  Dchi2={c2_nf-c2_c_f:.1f} ({100*(c2_nf-c2_c_f)/tot_f:.0f}%)')
