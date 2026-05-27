"""
Three-component model: B + Bt + C

B  = logMh - logMh_MW  → permanent baseline → fainter (K_B > 0)
Bt = S_eff(z_obs)      → current acceleration → fainter (K_Bt > 0)
C  = aggregation youth  → collision brightness → brighter (K_C < 0)
"""
import numpy as np
from scipy.integrate import quad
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
    return min(max(10**lz,0.1),5.0)

def logM_halo(logM): return 11.5+1.3*(logM-10.0)
logM_MW = 10.5; logMh_MW = logM_halo(logM_MW); z_form_MW = z_form_downsizing(logM_MW)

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
z_d=data[:,0]; mB_d=data[:,1]; x1_d=data[:,2]
c_d=data[:,3]; host_d=data[:,4]; mu_err_d=data[:,5]
N=len(z_d); w=1.0/mu_err_d**2

def mu_lcdm(zv):
    h=0.68; Or=2.47e-5/h**2*(1+0.2271*N_eff)
    zf=np.linspace(0.001,zv,300)
    E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+(1-D0))
    dc=np.trapezoid(c_km/(E*68.0),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25

mu_arr=np.array([mu_lcdm(z) for z in z_d])
res_raw = mB_d + ALPHA_SALT*x1_d - BETA_SALT*c_d - mu_arr

print("Computing per-galaxy quantities...")
logMh_arr = np.zeros(N)
z_form_arr = np.zeros(N)
S_host = np.zeros(N)
A_host = np.zeros(N)

for i in range(N):
    lm=host_d[i]; logMh_arr[i]=logM_halo(lm)
    zf=z_form_downsizing(lm); zf=max(zf,z_d[i]+0.01)
    z_form_arr[i] = zf
    za, Aa = solve_A_host(zf, z_d[i])
    if za is not None and len(Aa) > 0:
        A_host[i] = float(Aa[-1])
    else:
        A_host[i] = float(A_g(z_d[i]))
    S_host[i] = S_eff(A_host[i])
    if (i+1)%400==0: print("  %d/%d"%(i+1,N))

def chi2_marg(d):
    W=np.sum(w); Wd=np.sum(w*d); Wdd=np.sum(w*d**2)
    return Wdd-Wd**2/W

chi2_null = chi2_marg(res_raw)

# ============================================================
# Components
# ============================================================
B  = logMh_arr - logMh_MW          # permanent baseline
Bt = S_host                          # current acceleration rate

# C candidates: aggregation youth → collision brightness
# Youth measures: younger = more active aggregation = more collisions = brighter
C_candidates = {
    "C1: z_form_MW - z_form": z_form_MW - z_form_arr,
    "C2: 1/z_form": 1.0 / np.maximum(z_form_arr, 0.1),
    "C3: A_init - A_host": A_init - A_host,
    "C4: (z_form_MW - z_form)^0.5": np.sqrt(np.maximum(z_form_MW - z_form_arr, 0)),
    "C5: S_eff - S_MW_est": S_host - S_eff(float(A_g(0.2))),  # excess over MW S_eff
}

# ============================================================
# Test each C candidate in B + Bt + C model
# ============================================================
print("\n" + "="*65)
print("THREE-COMPONENT: B + Bt + C")
print("="*65)

def fit3(d1, d2, d3):
    def f(par):
        K1,K2,K3 = par
        return chi2_marg(res_raw + K1*d1 + K2*d2 + K3*d3)
    r = minimize(f, [0.05, 0.2, -0.05], method='Nelder-Mead')
    return r.x, r.fun

# Baseline: B + Bt only
K_2, c2_2 = fit3(B, Bt, np.zeros(N))
print("\n  Baseline B+Bt:            K_B=%+.4f K_Bt=%+.4f  chi2=%.1f Dchi2=%.1f" % (
    K_2[0], K_2[1], c2_2, chi2_null-c2_2))

print("\n  %-35s %10s %10s %10s %8s %8s" % ("C candidate","K_B","K_Bt","K_C","chi2","Dchi2"))
print("  " + "-"*80)

best = (None, 0, 0, 0, 0, 0)
for name, C in C_candidates.items():
    K, c2 = fit3(B, Bt, C)
    dchi2 = chi2_null - c2
    all_right = (K[0] > 0 and K[1] > 0 and K[2] < 0)
    marker = " <-- ALL RIGHT" if all_right else ""
    print("  %-35s %+10.4f %+10.4f %+10.4f %8.1f %8.1f%s" % (
        name, K[0], K[1], K[2], c2, dchi2, marker))
    if dchi2 > best[3]:
        best = (name, K[0], K[1], K[2], c2, dchi2, C, all_right)

# ============================================================
# Best model analysis
# ============================================================
print("\n" + "="*65)
print("BEST MODEL: %s" % best[0])
print("="*65)
print("  K_B  = %+.4f  (permanent baseline → fainter)" % best[1])
print("  K_Bt = %+.4f  (current acceleration → fainter)" % best[2])
print("  K_C  = %+.4f  (collision brightness → brighter)" % best[3])
print("  chi2 = %.1f  Dchi2 = %.1f" % (best[4], best[5]))
print("  All signs correct: %s" % best[7])

res_best = res_raw + best[1]*B + best[2]*Bt + best[3]*best[6]

# Mass step
mask_hi = host_d >= 10.0; mask_lo = host_d < 10.0
def step(r):
    return (np.average(r[mask_hi], weights=w[mask_hi]) -
            np.average(r[mask_lo], weights=w[mask_lo]))
print("\n  Mass step: raw=%+.4f → corrected=%+.4f" % (step(res_raw), step(res_best)))

# b(z)
print("\n  b(z):")
z_bins = [(0.01,0.1),(0.1,0.2),(0.2,0.4),(0.4,0.7),(0.7,1.5)]
print("    %8s %8s %8s" % ("z_mid","b_raw","b_corr"))
for zl,zh in z_bins:
    zm=(zl+zh)/2; m=(z_d>=zl)&(z_d<zh)
    if m.sum()<20: continue
    xm=host_d[m]-10.0; wm=w[m]
    Wm=np.sum(wm); Wxm=np.sum(wm*xm); Wxxm=np.sum(wm*xm**2)
    detm=Wm*Wxxm-Wxm**2
    rm=res_raw[m]; Wym=np.sum(wm*rm); Wxym=np.sum(wm*xm*rm)
    b_raw=(Wm*Wxym-Wxm*Wym)/detm
    rm=res_best[m]; Wym=np.sum(wm*rm); Wxym=np.sum(wm*xm*rm)
    b_corr=(Wm*Wxym-Wxm*Wym)/detm
    print("    %8.2f %+8.4f %+8.4f" % (zm, b_raw, b_corr))

# ============================================================
# Model comparison
# ============================================================
print("\n" + "="*65)
print("MODEL PROGRESSION")
print("="*65)
print("  %-35s %5s %8s" % ("Model","Npar","Dchi2"))
print("  " + "-"*50)
print("  %-35s %5d %8.1f" % ("B only", 1, 24.5))
print("  %-35s %5d %8.1f" % ("B * I (old multiplicative)", 1, 25.8))
print("  %-35s %5d %8.1f" % ("B + Bt (additive)", 2, 46.1))
print("  %-35s %5d %8.1f" % ("B + Bt + C (3-comp)", 3, best[5]))

print("\n  Physical picture:")
print("    B  = permanent baseline: completed mass → more DE → fainter")
print("    Bt = current acceleration: S_eff at z_obs → active DE → fainter")
print("    C  = collision brightness: aggregation youth → active collisions → brighter")
