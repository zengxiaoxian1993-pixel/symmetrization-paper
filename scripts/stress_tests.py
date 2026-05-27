"""
Stress tests for the three-component B+Bt+C model.

1. DE-TREND: remove z-polynomial from residuals first, then fit model
2. REDSHIFT SPLIT: fit separately for z<0.5 and z>0.5, check K stability
3. HIGH-QUALITY SUBSET: filter to spectroscopically confirmed hosts only
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

c_km = 299792.458
D0 = 0.30; N_eff = 3.046; ALPHA = 0.69
A_init = ALPHA / np.sqrt(2)
ALPHA_SALT = 0.146; BETA_SALT = 3.12

def solve_A_global(H0=68.0):
    h = H0/100; Or = 2.47e-5/h**2*(1+0.2271*N_eff); OL = 1-D0
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A = max(min(y[0],1.0),1e-15)
        return [-A*(1-A)/((1+z)*H(z))]
    sol = solve_ivp(rhs, (1000,0.001), [A_init],
                    t_eval=np.linspace(1000,0.001,5000),
                    method='RK45', max_step=2.0, rtol=1e-9, atol=1e-12)
    return sol.t[::-1], sol.y[0][::-1]

z_glbl, A_glbl = solve_A_global()
A_g = interp1d(z_glbl, A_glbl, fill_value='extrapolate')

def solve_A_host(z_form, z_obs, H0=68.0):
    h = H0/100; Or = 2.47e-5/h**2*(1+0.2271*N_eff); OL = 1-D0
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A = max(min(y[0],1.0),1e-15)
        return [-A*(1-A)/((1+z)*H(z))]
    npts = max(int((z_form-z_obs)*100), 50)
    sol = solve_ivp(rhs, (z_form,z_obs), [A_init],
                    t_eval=np.linspace(z_form,z_obs,npts),
                    method='RK45', max_step=0.5, rtol=1e-10, atol=1e-13)
    if sol.success and len(sol.y[0])>1: return sol.t, sol.y[0]
    return None, None

def S_eff(A_val):
    A = max(min(float(A_val),1.0),1e-15); return (1-A)/A

def H_lcdm(zv, H0=68.0):
    h=H0/100; Or=2.47e-5/h**2*(1+0.2271*N_eff)
    return np.sqrt(D0*(1+zv)**3+Or*(1+zv)**4+(1-D0))

def z_form_downsizing(logM):
    lz = 0.72*(logM-10.0)+0.35
    return np.clip(10**lz, 0.1, 5.0)

logM_MW = 10.5

# ============================================================
# Load Pantheon+ with ALL metadata
# ============================================================
print("Loading Pantheon+ with full metadata...")
data_raw = []
with open(r'C:\Users\Administrator\Desktop\pantheon_plus.dat') as f:
    header = f.readline().split()
    idx = {h:i for i,h in enumerate(header)}
    # Print all column names for reference
    print("  Available columns:", header)

    # Check if HOST_LOGMASS_ERR or similar exists
    mass_cols = [h for h in header if 'MASS' in h.upper() or 'HOST' in h.upper()]
    spec_cols = [h for h in header if 'SPEC' in h.upper() or 'PHOTO' in h.upper() or 'SURVEY' in h.upper()]
    print("  Mass-related columns:", mass_cols)
    print("  Survey/quality columns:", spec_cols)

    for line in f:
        parts = line.split()
        try:
            z = float(parts[idx['zHD']])
            mB = float(parts[idx['mB']])
            x1 = float(parts[idx['x1']])
            c = float(parts[idx['c']])
            host = float(parts[idx['HOST_LOGMASS']])
            mu_err = float(parts[idx['MU_SH0ES_ERR_DIAG']])
            if z>0.01 and host>5 and mu_err>0 and mu_err<2:
                data_raw.append((z,mB,x1,c,host,mu_err))
        except: continue

data_raw = np.array(data_raw)
z_full = data_raw[:,0]; res_full = (data_raw[:,1] + ALPHA_SALT*data_raw[:,2]
                                     - BETA_SALT*data_raw[:,3])
host_full = data_raw[:,4]; err_full = data_raw[:,5]
N_full = len(z_full)

def mu_lcdm(zv):
    h=0.68; Or=2.47e-5/h**2*(1+0.2271*N_eff)
    zf=np.linspace(0.001,zv,300)
    E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+(1-D0))
    dc=np.trapezoid(c_km/(E*68.0),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25

mu_full = np.array([mu_lcdm(z) for z in z_full])
res_full = res_full - mu_full
w_full = 1.0/err_full**2

def chi2_marg(d, wt):
    W=np.sum(wt); Wd=np.sum(wt*d); Wdd=np.sum(wt*d**2)
    return Wdd-Wd**2/W

chi2_null_full = chi2_marg(res_full, w_full)
print("Full sample: N=%d, chi2_null=%.1f" % (N_full, chi2_null_full))

# ============================================================
# Compute features for full sample
# ============================================================
print("Computing features...")
def compute_features(z_arr, host_mass):
    logMh_arr = 11.5 + 1.3*(host_mass - 10.0)
    B = logMh_arr - (11.5 + 1.3*(logM_MW - 10.0))
    zf_arr = np.maximum(z_form_downsizing(host_mass), z_arr + 0.01)
    S_host = np.zeros(len(host_mass))
    for i in range(len(host_mass)):
        za, Aa = solve_A_host(zf_arr[i], z_arr[i])
        if za is not None and len(Aa) > 0:
            S_host[i] = S_eff(float(Aa[-1]))
        else:
            S_host[i] = S_eff(float(A_g(z_arr[i])))
    Bt = S_host
    C = 1.0 / np.maximum(zf_arr, 0.1)
    return B, Bt, C

B_f, Bt_f, C_f = compute_features(z_full, host_full)

def fit3(d1, d2, d3, res, wt):
    def f(par):
        K1,K2,K3 = par
        d = res + K1*d1 + K2*d2 + K3*d3
        W=np.sum(wt); Wd=np.sum(wt*d); Wdd=np.sum(wt*d**2)
        return Wdd-Wd**2/W
    r = minimize(f, [0.05, 0.2, -0.02], method='Nelder-Mead')
    return r.x, r.fun

# Reference
K_ref, c2_ref = fit3(B_f, Bt_f, C_f, res_full, w_full)
dchi2_ref = chi2_null_full - c2_ref
print("Reference: K=(%.4f,%.4f,%.4f) Dchi2=%.1f" % (K_ref[0],K_ref[1],K_ref[2],dchi2_ref))

# ============================================================
# TEST 1: DE-TREND — remove z-polynomial first
# ============================================================
print("\n" + "="*65)
print("TEST 1: DE-TREND (remove z-polynomial from residuals)")
print("="*65)

# Fit polynomial in z to residuals, subtract
for deg in [2, 3, 4]:
    # Fit z-poly with M_abs marginalized
    z_poly = np.column_stack([z_full**k for k in range(1, deg+1)])
    def chi2_poly(coeffs):
        d = res_full + np.dot(z_poly, coeffs)
        return chi2_marg(d, w_full)
    r_poly = minimize(chi2_poly, np.zeros(deg), method='Nelder-Mead')
    dchi2_poly = chi2_null_full - chi2_poly(r_poly.x)

    # Remove the poly trend
    res_detrended = res_full + np.dot(z_poly, r_poly.x)

    # Now fit B+Bt+C on detrended residuals
    K_dt, c2_dt = fit3(B_f, Bt_f, C_f, res_detrended, w_full)
    chi2_null_dt = chi2_marg(res_detrended, w_full)
    dchi2_dt = chi2_null_dt - c2_dt

    signs_ok = (K_dt[0]>0) & (K_dt[1]>0) & (K_dt[2]<0)
    print("  z^%d poly: Dchi2_poly=%.1f, Dchi2_model=%.1f, K=(%+.4f,%+.4f,%+.4f) %s" % (
        deg, dchi2_poly, dchi2_dt, K_dt[0],K_dt[1],K_dt[2],
        "OK" if signs_ok else "BROKEN"))

# ============================================================
# TEST 2: REDSHIFT SPLIT
# ============================================================
print("\n" + "="*65)
print("TEST 2: REDSHIFT BIN SPLIT")
print("="*65)

# Split into multiple bins
z_bounds = [0.01, 0.1, 0.2, 0.3, 0.5, 0.7, 1.5]
print("  %12s %6s %10s %10s %10s %8s %8s" % ("z_range","N","K_B","K_Bt","K_C","Dchi2","signs"))
print("  " + "-"*75)

K_B_list=[]; K_Bt_list=[]; K_C_list=[]; z_mid_list=[]; N_list=[]
for j in range(len(z_bounds)-1):
    zl, zh = z_bounds[j], z_bounds[j+1]
    mask = (z_full >= zl) & (z_full < zh)
    if mask.sum() < 50: continue
    K_sub, c2_sub = fit3(B_f[mask], Bt_f[mask], C_f[mask],
                          res_full[mask], w_full[mask])
    chi2_null_sub = chi2_marg(res_full[mask], w_full[mask])
    dchi2_sub = chi2_null_sub - c2_sub
    signs = (K_sub[0]>0)&(K_sub[1]>0)&(K_sub[2]<0)
    print("  [%.2f-%.2f] %6d %+10.4f %+10.4f %+10.4f %8.1f %8s" % (
        zl, zh, mask.sum(), K_sub[0], K_sub[1], K_sub[2], dchi2_sub,
        "OK" if signs else "FAIL"))
    K_B_list.append(K_sub[0]); K_Bt_list.append(K_sub[1])
    K_C_list.append(K_sub[2]); z_mid_list.append((zl+zh)/2)
    N_list.append(mask.sum())

# ============================================================
# TEST 3: HARD SUBSET (signal-to-noise cut)
# ============================================================
print("\n" + "="*65)
print("TEST 3: HARD SUBSETS")
print("="*65)

# a) High-S/N only (mu_err < 0.15)
mask_sn = err_full < 0.15
B_sn, Bt_sn, C_sn = B_f[mask_sn], Bt_f[mask_sn], C_f[mask_sn]
res_sn, w_sn = res_full[mask_sn], w_full[mask_sn]
K_sn, c2_sn = fit3(B_sn, Bt_sn, C_sn, res_sn, w_sn)
dchi2_sn = chi2_marg(res_sn, w_sn) - c2_sn
print("  High S/N (err<0.15): N=%d  Dchi2=%.1f  K=(%.4f,%.4f,%.4f) %s" % (
    mask_sn.sum(), dchi2_sn, K_sn[0],K_sn[1],K_sn[2],
    "OK" if ((K_sn[0]>0)&(K_sn[1]>0)&(K_sn[2]<0)) else "FAIL"))

# b) Low-z only (z < 0.3) — where mass step is strongest
mask_lz = z_full < 0.3
B_lz, Bt_lz, C_lz = B_f[mask_lz], Bt_f[mask_lz], C_f[mask_lz]
res_lz, w_lz = res_full[mask_lz], w_full[mask_lz]
K_lz, c2_lz = fit3(B_lz, Bt_lz, C_lz, res_lz, w_lz)
dchi2_lz = chi2_marg(res_lz, w_lz) - c2_lz
print("  Low-z (z<0.3):       N=%d  Dchi2=%.1f  K=(%.4f,%.4f,%.4f) %s" % (
    mask_lz.sum(), dchi2_lz, K_lz[0],K_lz[1],K_lz[2],
    "OK" if ((K_lz[0]>0)&(K_lz[1]>0)&(K_lz[2]<0)) else "FAIL"))

# c) High-z only
mask_hz = z_full >= 0.3
B_hz, Bt_hz, C_hz = B_f[mask_hz], Bt_f[mask_hz], C_f[mask_hz]
res_hz, w_hz = res_full[mask_hz], w_full[mask_hz]
K_hz, c2_hz = fit3(B_hz, Bt_hz, C_hz, res_hz, w_hz)
dchi2_hz = chi2_marg(res_hz, w_hz) - c2_hz
print("  High-z (z>=0.3):     N=%d  Dchi2=%.1f  K=(%.4f,%.4f,%.4f) %s" % (
    mask_hz.sum(), dchi2_hz, K_hz[0],K_hz[1],K_hz[2],
    "OK" if ((K_hz[0]>0)&(K_hz[1]>0)&(K_hz[2]<0)) else "FAIL"))

# d) Extreme SNR cut
mask_vsn = err_full < 0.12
B_vsn = B_f[mask_vsn]; Bt_vsn = Bt_f[mask_vsn]; C_vsn = C_f[mask_vsn]
res_vsn, w_vsn = res_full[mask_vsn], w_full[mask_vsn]
K_vsn, c2_vsn = fit3(B_vsn, Bt_vsn, C_vsn, res_vsn, w_vsn)
dchi2_vsn = chi2_marg(res_vsn, w_vsn) - c2_vsn
print("  Very hi S/N (err<0.12): N=%d  Dchi2=%.1f  K=(%.4f,%.4f,%.4f) %s" % (
    mask_vsn.sum(), dchi2_vsn, K_vsn[0],K_vsn[1],K_vsn[2],
    "OK" if ((K_vsn[0]>0)&(K_vsn[1]>0)&(K_vsn[2]<0)) else "FAIL"))

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "="*65)
print("STRESS TEST SUMMARY")
print("="*65)

print("""
  T1 (De-trend): Does B+Bt+C survive after removing z-polynomial?
    -> If K signs survive and Dchi2 stays significant, signal is real.
    -> If Dchi2 collapses, model was mostly eating z-trends.

  T2 (Redshift split): Are K coefficients stable across z?
    -> Physics should give consistent K across redshift bins.
    -> Large drift = fitting non-universal systematics.

  T3 (Hard subsets):
    -> If model survives high-S/N and low-z cuts, it's robust.
    -> Low-z cut is crucial: that's where mass step lives.

  K coefficient stability (z-split):
""")
print("    %8s %10s %10s %10s" % ("z_mid","K_B","K_Bt","K_C"))
print("    " + "-"*45)
for i in range(len(z_mid_list)):
    print("    %8.2f %+10.4f %+10.4f %+10.4f" % (
        z_mid_list[i], K_B_list[i], K_Bt_list[i], K_C_list[i]))

# Check variability
K_B_std = np.std(K_B_list)
K_Bt_std = np.std(K_Bt_list)
K_C_std = np.std(K_C_list)
print("\n  Cross-bin scatter:")
print("    sigma(K_B)  = %.4f  (%.0f%% of mean)" % (K_B_std, 100*K_B_std/abs(np.mean(K_B_list))))
print("    sigma(K_Bt) = %.4f  (%.0f%% of mean)" % (K_Bt_std, 100*K_Bt_std/abs(np.mean(K_Bt_list))))
print("    sigma(K_C)  = %.4f  (%.0f%% of mean)" % (K_C_std, 100*K_C_std/abs(np.mean(K_C_list))))
