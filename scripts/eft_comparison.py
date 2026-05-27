"""
EFT vs Symmetrization comparison.

Question 1: Does the 3-component model beat free-parameter EFT of DE?
Question 2: Can AT+B+C be embedded in the evolution equations?

EFT of DE: w(z) = w0 + wa*z/(1+z) → 2 free params for DE alone
Our model: AT computed from A-field ODE → 0 free params for DE z-dependence
           K_B, K_C fitted → 2 free params for mass-dependent effects

If AT captures the z-dependence BETTER than w0-wa with fewer params, we win.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, minimize_scalar

c_km = 299792.458; D0 = 0.30; Neff = 3.046; ALPHA = 0.69
A_init = ALPHA/np.sqrt(2)
ALPHA_SALT = 0.146; BETA_SALT = 3.12

def solve_A_global(H0=68.0):
    h = H0/100; Or = 2.47e-5/h**2*(1+0.2271*Neff); OL = 1-D0
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A = max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    sol = solve_ivp(rhs,(1000,0.001),[A_init],t_eval=np.linspace(1000,0.001,5000),
                    method='RK45',max_step=2.0,rtol=1e-9,atol=1e-12)
    return sol.t[::-1],sol.y[0][::-1]
z_glbl,A_glbl = solve_A_global(); A_g = interp1d(z_glbl,A_glbl,fill_value='extrapolate')

def solve_A_host(z_form,z_obs,H0=68.0):
    h = H0/100; Or = 2.47e-5/h**2*(1+0.2271*Neff); OL = 1-D0
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A = max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    npts = max(int((z_form-z_obs)*100),50)
    sol = solve_ivp(rhs,(z_form,z_obs),[A_init],t_eval=np.linspace(z_form,z_obs,npts),
                    method='RK45',max_step=0.5,rtol=1e-10,atol=1e-13)
    if sol.success and len(sol.y[0])>1: return sol.t,sol.y[0]
    return None,None

def S_eff(A_val): A = max(min(float(A_val),1.0),1e-15); return (1-A)/A
def H_lcdm(zv,H0=68.0):
    h = H0/100; Or = 2.47e-5/h**2*(1+0.2271*Neff)
    return np.sqrt(D0*(1+zv)**3+Or*(1+zv)**4+(1-D0))
def z_form_downsizing(logM): return np.clip(10**(0.72*(logM-10.0)+0.35),0.1,5.0)
logM_MW = 10.5; logMh_MW = 11.5+1.3*(logM_MW-10.0); z_form_MW = z_form_downsizing(logM_MW)

def mu_lcdm(zv):
    h = 0.68; Or = 2.47e-5/h**2*(1+0.2271*Neff)
    zf = np.linspace(0.001,zv,300); E = np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+(1-D0))
    dc = np.trapezoid(c_km/(E*68.0),zf); return 5*np.log10(max(dc*(1+zv),1e-10))+25

def chi2_marg(d,wt):
    W = np.sum(wt); Wd = np.sum(wt*d); Wdd = np.sum(wt*d**2); return Wdd-Wd**2/W

# Load Pantheon+
print("Loading...")
data = []
with open(r'C:\Users\Administrator\Desktop\pantheon_plus.dat') as f:
    header = f.readline().split(); idx = {h:i for i,h in enumerate(header)}
    for line in f:
        parts = line.split()
        try:
            z = float(parts[idx['zHD']]); mB = float(parts[idx['mB']])
            x1 = float(parts[idx['x1']]); c = float(parts[idx['c']])
            host = float(parts[idx['HOST_LOGMASS']]); mu_err = float(parts[idx['MU_SH0ES_ERR_DIAG']])
            if z>0.01 and host>5 and mu_err>0 and mu_err<2: data.append((z,mB,x1,c,host,mu_err))
        except: continue
data = np.array(data)
z_d = data[:,0]; host_d = data[:,4]; err_d = data[:,5]
N = len(z_d); w = 1.0/err_d**2
mu_arr = np.array([mu_lcdm(z) for z in z_d])
res_raw = data[:,1] + ALPHA_SALT*data[:,2] - BETA_SALT*data[:,3] - mu_arr
chi2_null = chi2_marg(res_raw, w)

# Compute AT, B, C
print("Computing AT, B, C...")
AT = np.zeros(N); B = np.zeros(N); C = np.zeros(N)
for i in range(N):
    zf_mw = max(z_form_MW, z_d[i]+0.01); za, Aa = solve_A_host(zf_mw, z_d[i])
    AT[i] = S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(A_g(z_d[i])))
    B[i] = (11.5+1.3*(host_d[i]-10.0)) - logMh_MW
    zf_h = max(z_form_downsizing(host_d[i]), z_d[i]+0.01); C[i] = 1.0/max(zf_h, 0.1)

# ================================================================
# MODEL 1: EFT of DE — w0-wa parameterization
# ================================================================
# Modify distance modulus: H(z) → H(z) * sqrt(Omega_DE(z)/Omega_Lambda)
# where Omega_DE(z) = Omega_Lambda * exp(3*integral[(1+w(z'))/(1+z')]dz')
# w(z) = w0 + wa*z/(1+z)
# Simplified: add polynomial in z to residuals (equivalent to w0-wa at low order)

print("\n" + "="*65)
print("EFT of DE vs Symmetrization")
print("="*65)

# EFT z-polynomial proxy (same flexibility as w0-wa for SN distances)
# mu(z) corrections from w0-wa are smooth in z → can be approximated by low-order poly
results_eft = {}
for deg in [1, 2, 3, 4]:
    z_poly = np.column_stack([z_d**k for k in range(1, deg+1)])
    def chi2_eft(cf): return chi2_marg(res_raw + np.dot(z_poly, cf), w)
    r = minimize(chi2_eft, np.zeros(deg), method='Nelder-Mead')
    dchi2 = chi2_null - r.fun
    results_eft[deg] = (dchi2, r.x)
    print("  EFT proxy z^%d:  Dchi2=%.1f  (Npar=%d)" % (deg, dchi2, deg))

# ================================================================
# MODEL 2: AT only (0 fitted params — all z-dependence from physics)
# ================================================================
def fit_AT(K): return chi2_marg(res_raw + K*AT, w)
rAT = minimize_scalar(fit_AT, bounds=(0.01, 5), method='bounded')
dchi2_AT = chi2_null - rAT.fun
print("\n  AT(z) only:    Dchi2=%.1f  (Npar=1, K_AT=%.4f)" % (dchi2_AT, rAT.x))
print("                 AT computed from A-field ODE — functional form is FREE (0 params)")
print("                 Only amplitude K_AT is fitted (1 param)")

# ================================================================
# MODEL 3: AT + B + C (3 fitted params)
# ================================================================
def fit_ABC(p):
    return chi2_marg(res_raw + p[0]*AT + p[1]*B + p[2]*C, w)
rABC = minimize(fit_ABC, [0.5, 0.02, -0.02], method='Nelder-Mead')
dchi2_ABC = chi2_null - rABC.fun
print("\n  AT+B+C:        Dchi2=%.1f  (Npar=3)" % dchi2_ABC)

# ================================================================
# COMPARISON TABLE
# ================================================================
print("\n" + "="*65)
print("COMPARISON: EFT vs Symmetrization")
print("="*65)
print("  %-30s %5s %8s %8s" % ("Model", "Npar", "Dchi2", "Dchi2/par"))
print("  " + "-"*55)

# EFT
for deg in [1,2,3,4]:
    print("  %-30s %5d %8.1f %8.1f" % ("EFT z^%d polynomial" % deg, deg, results_eft[deg][0], results_eft[deg][0]/deg))

# Our models
print("  %-30s %5d %8.1f %8.1f" % ("AT(z) [computed, K_AT free]", 1, dchi2_AT, dchi2_AT))
print("  %-30s %5d %8.1f %8.1f" % ("AT+B+C [mass-dependent]", 3, dchi2_ABC, dchi2_ABC/3))

# ================================================================
# KEY QUESTION: Can AT replace the z-polynomial?
# ================================================================
print("\n" + "="*65)
print("KEY: Can AT(z) replace the EFT z-polynomial?")
print("="*65)

# Test: fit z-poly AFTER AT correction
for deg in [1, 2]:
    z_poly = np.column_stack([z_d**k for k in range(1, deg+1)])
    def chi2_AT_poly(cf):
        return chi2_marg(res_raw + rAT.x*AT + np.dot(z_poly, cf), w)
    r_ap = minimize(chi2_AT_poly, np.zeros(deg), method='Nelder-Mead')
    residual_eft_after_AT = chi2_marg(res_raw + rAT.x*AT, w) - r_ap.fun
    print("  After AT correction, z^%d adds Dchi2 = %.1f" % (deg, residual_eft_after_AT))

# Reverse: fit AT after z-poly correction
for deg in [1, 2, 3]:
    z_poly = np.column_stack([z_d**k for k in range(1, deg+1)])
    r_poly = minimize(lambda cf: chi2_marg(res_raw + np.dot(z_poly, cf), w),
                      np.zeros(deg), method='Nelder-Mead')
    res_dt = res_raw + np.dot(z_poly, r_poly.x)
    def chi2_AT_after(K): return chi2_marg(res_dt + K*AT, w)
    r_aa = minimize_scalar(chi2_AT_after, bounds=(0.01, 5), method='bounded')
    residual_AT_after_eft = chi2_marg(res_dt, w) - r_aa.fun
    print("  After z^%d correction, AT adds Dchi2 = %.1f" % (deg, residual_AT_after_eft))

# ================================================================
# EMBEDDING: AT as modification to H(z)
# ================================================================
print("\n" + "="*65)
print("EMBEDDING: AT in the evolution equations")
print("="*65)
print("""
  AT(z) = S_eff(A_MW(z)) is computed from:
    dA/dz = -A(1-A)/((1+z)*H(z))
    A(z_form_MW) = A_init = 0.4879

  This is the SAME ODE that governs the A-field in the symmetrization
  framework's evolution stage (Eq. 3 in the paper).

  AT(z) enters the distance modulus as:
    mu_corrected = mu_LCDM + K_AT * S_eff(A_MW(z))

  Equivalent to modifying H(z):
    H_eff(z) = H_LCDM(z) * (1 + delta(z))
    where delta(z) encodes the MW's aggregation flux

  The B and C terms are host-specific:
    B_i = logMh_i - logMh_MW → permanent baseline difference
    C_i = 1/z_form_i       → collision brightening

  Full 3-component embedded expansion:
    mu_i = 5*log10(d_L(z_i, H_eff)) + 25 + K_B*B_i + K_C*C_i

  Where H_eff(z) includes AT(z) as a z-dependent modification
  to the background expansion, and B_i, C_i are per-SN corrections.
""")

# ================================================================
# Bottom line
# ================================================================
print("="*65)
print("BOTTOM LINE")
print("="*65)

# How many EFT params needed to match AT's Dchi2?
for deg in [1,2,3,4]:
    if results_eft[deg][0] >= dchi2_AT:
        print("  EFT needs z^%d (Npar=%d) to match AT's Dchi2=%.1f (Npar=1)" % (
            deg, deg, dchi2_AT))
        break

print("  AT's functional form comes from A-field ODE — 0 empirical params")
print("  EFT's z-polynomial is purely empirical — %d params" % deg)
print()
print("  AT+B+C uses 2 of 3 params for MASS-dependent effects (B, C)")
print("  EFT of DE has NO mass-dependent terms — cannot explain mass step")
print("  → This is the unique advantage: mass step = smoking gun")
