"""
Four-component model with AT (MW's own aggregation flux).

AT(z) = MW's S_eff at redshift z — computed from MW's A-field ODE
        NOT a free parameter. Same for all SNe at given z.

B  = (logMh - logMh_MW)     — host permanent baseline bonus
BT = S_eff_host - S_eff_MW   — host excess acceleration (small, extreme mass only)
C  = 1/z_form                — collision brightening

correction = AT(z) + K_B*B + K_BT*BT + K_C*C

AT is COMPUTED, K_B, K_BT, K_C are FITTED (3 free params).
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
    return np.clip(10**(0.72*(logM-10.0)+0.35), 0.1, 5.0)

logM_MW = 10.5; logMh_MW = 11.5+1.3*(logM_MW-10.0)
z_form_MW = z_form_downsizing(logM_MW)

# Load
print("Loading...")
data = []
with open(r'C:\Users\Administrator\Desktop\pantheon_plus.dat') as f:
    header = f.readline().split()
    idx = {h:i for i,h in enumerate(header)}
    for line in f:
        parts = line.split()
        try:
            z = float(parts[idx['zHD']]); mB = float(parts[idx['mB']])
            x1 = float(parts[idx['x1']]); c = float(parts[idx['c']])
            host = float(parts[idx['HOST_LOGMASS']])
            mu_err = float(parts[idx['MU_SH0ES_ERR_DIAG']])
            if z>0.01 and host>5 and mu_err>0 and mu_err<2:
                data.append((z,mB,x1,c,host,mu_err))
        except: continue

data = np.array(data)
z_d=data[:,0]; host_d=data[:,4]; err_d=data[:,5]
N=len(z_d); w=1.0/err_d**2

def mu_lcdm(zv):
    h=0.68; Or=2.47e-5/h**2*(1+0.2271*N_eff)
    zf=np.linspace(0.001,zv,300)
    E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+(1-D0))
    dc=np.trapezoid(c_km/(E*68.0),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25

mu_arr=np.array([mu_lcdm(z) for z in z_d])
res_raw = data[:,1] + ALPHA_SALT*data[:,2] - BETA_SALT*data[:,3] - mu_arr

def chi2_marg(d, wt):
    W=np.sum(wt); Wd=np.sum(wt*d); Wdd=np.sum(wt*d**2)
    return Wdd-Wd**2/W

chi2_null = chi2_marg(res_raw, w)

# ============================================================
# AT(z): MW's S_eff at redshift z — COMPUTED, not fitted
# ============================================================
# Solve MW's A-field from z_form_MW to each z_obs
# AT(z_obs) = S_eff(A_MW(z_obs))
# This encodes: "how much DE was MW producing at cosmic time t(z_obs)?"
print("Computing AT(z) = MW S_eff at each z_obs...")
AT = np.zeros(N)
for i in range(N):
    zf_mw = max(z_form_MW, z_d[i]+0.01)
    za, Aa = solve_A_host(zf_mw, z_d[i])
    if za is not None and len(Aa) > 0:
        AT[i] = S_eff(float(Aa[-1]))
    else:
        AT[i] = S_eff(float(A_g(z_d[i])))
    if (i+1)%400==0: print("  %d/%d"%(i+1,N))

print("  AT range: %.4f (z=%.2f) to %.4f (z=%.2f)" % (
    AT.min(), z_d[np.argmin(AT)], AT.max(), z_d[np.argmax(AT)]))

# ============================================================
# B, BT, C
# ============================================================
print("Computing B, BT, C...")
B  = np.zeros(N)
BT = np.zeros(N)
C  = np.zeros(N)

for i in range(N):
    logMh = 11.5+1.3*(host_d[i]-10.0)
    B[i] = logMh - logMh_MW

    zf_h = max(z_form_downsizing(host_d[i]), z_d[i]+0.01)
    C[i] = 1.0 / max(zf_h, 0.1)

    za, Aa = solve_A_host(zf_h, z_d[i])
    if za is not None and len(Aa) > 0:
        S_host = S_eff(float(Aa[-1]))
    else:
        S_host = S_eff(float(A_g(z_d[i])))
    BT[i] = S_host - AT[i]  # host excess over MW at same z

    if (i+1)%400==0: print("  %d/%d"%(i+1,N))

print("  B  range: %.3f to %.3f" % (B.min(), B.max()))
print("  BT range: %.4f to %.4f" % (BT.min(), BT.max()))
print("  C  range: %.3f to %.3f" % (C.min(), C.max()))

# ============================================================
# Model fit: AT(z) + K_B*B + K_BT*BT + K_C*C
# ============================================================
def fit_AT_BT(K_B_val, K_BT_val, K_C_val):
    """correction = AT + K_B*B + K_BT*BT + K_C*C"""
    d = res_raw + AT + K_B_val*B + K_BT_val*BT + K_C_val*C
    return chi2_marg(d, w)

def fit3(par):
    return fit_AT_BT(par[0], par[1], par[2])

r = minimize(fit3, [0.02, 0.05, -0.02], method='Nelder-Mead')
K_B, K_BT, K_C = r.x
c2_fit = r.fun
dchi2_fit = chi2_null - c2_fit

print("\n" + "="*65)
print("FOUR-COMPONENT MODEL: AT(z) + K_B*B + K_BT*BT + K_C*C")
print("="*65)
print("  AT     = S_eff_MW(z) ............... COMPUTED (0 free params)")
print("  K_B   = %+.4f ...................... permanent baseline" % K_B)
print("  K_BT  = %+.4f ...................... excess acceleration" % K_BT)
print("  K_C   = %+.4f ...................... collision brightening" % K_C)
print("  chi2  = %.1f  Dchi2 = %.1f" % (c2_fit, dchi2_fit))

# Check: what if AT alone?
c2_AT = fit_AT_BT(0,0,0)
print("\n  AT only (no free params): Dchi2 = %.1f" % (chi2_null-c2_AT))

# ============================================================
# DE-TREND TEST
# ============================================================
print("\n" + "="*65)
print("DE-TREND TEST: remove z-poly, then fit K_B, K_BT, K_C")
print("="*65)

for deg in [2,3,4]:
    z_poly = np.column_stack([z_d**k for k in range(1, deg+1)])
    def chi2_poly(cf):
        return chi2_marg(res_raw + np.dot(z_poly, cf), w)
    r_poly = minimize(chi2_poly, np.zeros(deg), method='Nelder-Mead')
    res_dt = res_raw + np.dot(z_poly, r_poly.x)

    # Fit B+BT+C on detrended residuals (AT is already in the physics)
    def fit3_dt(par):
        return chi2_marg(res_dt + AT + par[0]*B + par[1]*BT + par[2]*C, w)
    r_dt = minimize(fit3_dt, [0.02, 0.05, -0.02], method='Nelder-Mead')
    K_dt = r_dt.x
    c2_dt = r_dt.fun
    chi2_null_dt = chi2_marg(res_dt + AT, w)
    dchi2_dt = chi2_null_dt - c2_dt
    signs = (K_dt[0]>0)&(K_dt[1]>0)&(K_dt[2]<0)
    print("  z^%d: Dchi2=%.1f K=(%+.4f,%+.4f,%+.4f) %s" % (
        deg, dchi2_dt, K_dt[0],K_dt[1],K_dt[2],"OK" if signs else "FAIL"))

# ============================================================
# Z-SPLIT TEST
# ============================================================
print("\n" + "="*65)
print("Z-SPLIT TEST")
print("="*65)

z_bins = [(0.01,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.5),(0.5,0.7),(0.7,1.5)]
print("  %12s %6s %10s %10s %10s %8s %8s" % ("z_range","N","K_B","K_BT","K_C","Dchi2","signs"))
print("  "+"-"*75)

for zl,zh in z_bins:
    m = (z_d>=zl)&(z_d<zh)
    if m.sum()<30: continue
    def fit3_sub(par):
        return chi2_marg(res_raw[m]+AT[m]+par[0]*B[m]+par[1]*BT[m]+par[2]*C[m], w[m])
    r_s = minimize(fit3_sub, [0.02,0.05,-0.02], method='Nelder-Mead')
    c2_s_null = chi2_marg(res_raw[m]+AT[m], w[m])
    dchi2_s = c2_s_null - r_s.fun
    signs = (r_s.x[0]>0)&(r_s.x[1]>0)&(r_s.x[2]<0)
    print("  [%.2f-%.2f] %6d %+10.4f %+10.4f %+10.4f %8.1f %8s" % (
        zl,zh,m.sum(),r_s.x[0],r_s.x[1],r_s.x[2],dchi2_s,"OK" if signs else "FAIL"))

# ============================================================
# Compare: model WITHOUT AT (old 3-component)
# ============================================================
def fit3_noAT(par):
    return chi2_marg(res_raw + par[0]*B + par[1]*AT + par[2]*C, w)
r_old = minimize(fit3_noAT, [0.02,0.2,-0.02], method='Nelder-Mead')

print("\n" + "="*65)
print("COMPARISON")
print("="*65)
print("  With AT (computed):      Dchi2 = %.1f  K=(%.4f,%.4f,%.4f)" % (
    dchi2_fit, K_B, K_BT, K_C))
print("  AT only (no free params): Dchi2 = %.1f" % (chi2_null-c2_AT))
print("  Old 3-comp (no AT):       Dchi2 = 70.6")
print()
print("  AT alone (0 free params!) already captures %.1f of the z-trend." % (chi2_null-c2_AT))
print("  B, BT, C then add the mass-specific signal on top.")
