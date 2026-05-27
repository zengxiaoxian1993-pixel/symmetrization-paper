"""
Physical decomposition of expansion:
  1. Uniform expansion (baseline) — shared by all galaxies, MW sets baseline
  2. Accelerated expansion (excess) — from aggregation phase, host-specific

I = integral of S_eff/(H*(1+z)) = total DE from aggregation phase
MW's I_MW = integral over MW's full history → absorbed into M_abs
Host's I_host = integral over host's history → excess over MW

The key distinction:
  - MW: old, z_form=5.0, aggregation done long ago → low S_eff today
  - Low-mass host: young, z_form=0.5-2.0, aggregation recent → high S_eff now

What we observe as "mass step" is the DIFFERENCE in I between host and MW.
"""
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, minimize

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

def I_local(z_lo, z_hi, z_form):
    if z_hi<=z_lo+0.001: return 0
    za, Aa = solve_A_host(z_form, z_lo)
    if za is None:
        def f(z): return S_eff(A_g(z))/(H_lcdm(z)*(1+z))
        val,_ = quad(f, z_lo, z_hi, limit=200); return val
    Ah = interp1d(za[::-1], Aa[::-1], fill_value='extrapolate')
    def f(z): return S_eff(Ah(z))/(H_lcdm(z)*(1+z))
    val,_ = quad(f, z_lo, z_hi, limit=200); return val

def z_form_downsizing(logM):
    lz = 0.72*(logM-10.0)+0.35
    return min(max(10**lz,0.1),5.0)

def logM_halo(logM): return 11.5+1.3*(logM-10.0)
logM_MW = 10.5; logMh_MW = logM_halo(logM_MW); z_form_MW = z_form_downsizing(logM_MW)

# Load data
print("Loading data...")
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

print("Computing I_local + I_MW for %d SNe..." % N)
I_l = np.zeros(N)
I_mw_at_host_z = np.zeros(N)  # MW's I observed at host's z_obs
logMh_arr = np.zeros(N)

for i in range(N):
    lm=host_d[i]; logMh_arr[i]=logM_halo(lm)
    zf_h = z_form_downsizing(lm); zf_h = max(zf_h, z_d[i]+0.01)
    I_l[i] = I_local(z_d[i], zf_h, zf_h)

    # MW's I as if MW were observed at this host's z_obs
    zf_mw = max(z_form_MW, z_d[i]+0.01)
    I_mw_at_host_z[i] = I_local(z_d[i], zf_mw, zf_mw)

    if (i+1)%400==0: print("  %d/%d"%(i+1,N))

# ============================================================
# Physical decomposition
# ============================================================
print("\n" + "="*65)
print("PHYSICAL DECOMPOSITION OF EXPANSION")
print("="*65)

print("""
  Uniform expansion (baseline):
    - S_eff(z) after aggregation is complete
    - Same for ALL galaxies at given z
    - MW's S_eff today = %.4f → A_MW = %.4f
    - Absorbed into M_abs (same for all SNe)

  Accelerated expansion (excess):
    - Extra S_eff during aggregation phase
    - Different for each host (depends on z_form)
    - I_host = integral of S_eff/(H*(1+z)) over [z_obs, z_form]
    - I_MW   = integral of S_eff over [z_obs, z_form_MW]
    - EXCESS = I_host - I_MW

  The excess is what creates the mass-dependent signal.
""" % (S_eff(float(A_g(0.2))), float(A_g(0.2))))

# MW reference
print("-"*65)
print("MW reference values:")
for z_ref in [0.1, 0.3, 0.5, 1.0]:
    A_mw_z = float(A_g(z_ref))
    S_mw_z = S_eff(A_mw_z)
    zf_mw = max(z_form_MW, z_ref+0.01)
    I_mw = I_local(z_ref, zf_mw, zf_mw)
    print("  z=%.1f: A_MW=%.4f  S_eff=%.4f  I_MW(z_obs=%.1f, z_form=%.1f)=%.4f" % (
        z_ref, A_mw_z, S_mw_z, z_ref, zf_mw, I_mw))

# ============================================================
# Excess expansion = I_host - I_MW
# ============================================================
excess_I = I_l - I_mw_at_host_z

print("\n" + "="*65)
print("EXCESS EXPANSION: delta_I = I_host - I_MW")
print("="*65)
print("  I_host range:     %.4f to %.4f" % (I_l.min(), I_l.max()))
print("  I_MW range:       %.4f to %.4f" % (I_mw_at_host_z.min(), I_mw_at_host_z.max()))
print("  Excess range:     %.4f to %.4f" % (excess_I.min(), excess_I.max()))

# ============================================================
# Model: excess expansion ONLY (MW baseline removed)
# ============================================================
def chi2_marg(d):
    W=np.sum(w); Wd=np.sum(w*d); Wdd=np.sum(w*d**2)
    return Wdd-Wd**2/W

chi2_null = chi2_marg(res_raw)

# Model A: K * excess_I (pure excess, no mass weighting)
def chi2_excess(K):
    return chi2_marg(res_raw + K*excess_I)
r_ex = minimize_scalar(chi2_excess, bounds=(-1,1), method='bounded')
print("\n  Model A: K * (I_host - I_MW)")
print("  K=%.5f  chi2=%.1f  Dchi2=%.1f" % (r_ex.x, r_ex.fun, chi2_null-r_ex.fun))

# Model B: K * excess weighted by logMh (aggregation generation count)
# excess * logMh because: total_DE = generation_count * flux_per_generation
# generation_count ∝ logMh (logarithmic aggregation)
# flux_per_generation ∝ excess_I (S_eff integral)
delta_B = excess_I * logMh_arr
def chi2_B(K):
    return chi2_marg(res_raw + K*delta_B)
r_B = minimize_scalar(chi2_B, bounds=(-0.1, 0.1), method='bounded')
print("\n  Model B: K * (I_host - I_MW) * logMh")
print("  K=%.5f  chi2=%.1f  Dchi2=%.1f" % (r_B.x, r_B.fun, chi2_null-r_B.fun))

# Model C: K * excess * (logMh - logMh_MW) — excess relative to MW
delta_C = excess_I * (logMh_arr - logMh_MW)
def chi2_C(K):
    return chi2_marg(res_raw + K*delta_C)
r_C = minimize_scalar(chi2_C, bounds=(-0.1, 0.1), method='bounded')
print("\n  Model C: K * (I_host - I_MW) * (logMh - logMh_MW)")
print("  K=%.5f  chi2=%.1f  Dchi2=%.1f" % (r_C.x, r_C.fun, chi2_null-r_C.fun))

# Model D: Compare with old subtraction model
delta_old = (logMh_arr - logMh_MW) * I_l
def chi2_old(K):
    return chi2_marg(res_raw + K*delta_old)
r_old = minimize_scalar(chi2_old, bounds=(-1,1), method='bounded')
print("\n  Model D (old): K * (logMh - logMh_MW) * I_host")
print("  K=%.5f  chi2=%.1f  Dchi2=%.1f" % (r_old.x, r_old.fun, chi2_null-r_old.fun))

# ============================================================
# I_MW as a function of z_obs
# ============================================================
print("\n" + "="*65)
print("I_MW(z_obs): MW's aggregation integral at different z")
print("="*65)
print("  I_MW = integral from z_obs to z_form_MW")
print("  This is the 'baseline' that gets absorbed into M_abs")
print()
print("  %8s %10s %10s %10s" % ("z_obs", "I_MW", "S_eff(z_obs)", "uniform?"))
print("  " + "-"*45)
for z in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0]:
    zf = max(z_form_MW, z+0.01)
    Imw = I_local(z, zf, zf)
    A_val = float(A_g(z))
    S_val = S_eff(A_val)
    uniform = "YES" if S_val < 0.6 else "no (S=%.2f)" % S_val
    print("  %8.2f %10.4f %10.4f %10s" % (z, Imw, S_val, uniform))

# ============================================================
# I_excess decomposition by mass and z
# ============================================================
print("\n" + "="*65)
print("I_EXCESS = I_host - I_MW by mass and redshift")
print("="*65)

mass_examples = [8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5]
z_examples = [0.1, 0.3, 0.5, 1.0]

print("  %8s" % "logM\\z", end="")
for z in z_examples: print("%10.2f" % z, end="")
print()
print("  " + "-"*72)

for logM in mass_examples:
    zf = z_form_downsizing(logM)
    print("  %8.1f" % logM, end="")
    for z in z_examples:
        zfh = max(zf, z+0.01)
        zfmw = max(z_form_MW, z+0.01)
        Ih = I_local(z, zfh, zfh)
        Imw = I_local(z, zfmw, zfmw)
        exc = Ih - Imw
        # Show excess, with sign
        sign = "+" if exc >= 0 else ""
        print("%s%.4f" % (sign, exc), end="  ")
    print()

# ============================================================
# Key insight: aggregation "completeness"
# ============================================================
print("\n" + "="*65)
print("AGGREGATION COMPLETENESS")
print("="*65)
print("""
  MW (logM=10.5): z_form=5.0 → aggregation COMPLETE by z~2-3
    → S_eff ~ 0.58 (uniform) since z~3
    → I_MW is mainly from very early universe

  Lo-mass (logM=9.0): z_form=0.43 → aggregation just NOW completing
    → S_eff still elevated (0.8-1.5) in recent past
    → I_host is much larger than I_MW in the overlapping z range

  The excess I = I_host - I_MW captures:
    "How much MORE DE did this host produce compared to MW?"

  Since MW is at 67th percentile in mass but likely >90th percentile
  in "aggregation completeness", most hosts have excess I > 0.
""")

# ============================================================
# Summary
# ============================================================
print("="*65)
print("SUMMARY: I decomposition")
print("="*65)

results = [
    ("Null", chi2_null, 0),
    ("A: K*(I_host - I_MW)", r_ex.fun, chi2_null-r_ex.fun),
    ("B: K*(I_host - I_MW)*logMh", r_B.fun, chi2_null-r_B.fun),
    ("C: K*(I_host - I_MW)*(logMh-logMh_MW)", r_C.fun, chi2_null-r_C.fun),
    ("D: K*(logMh-logMh_MW)*I_host (old)", r_old.fun, chi2_null-r_old.fun),
]
print("\n  %-45s %8s %8s" % ("Model", "chi2", "Dchi2"))
print("  " + "-"*65)
for name, c2, dc2 in results:
    print("  %-45s %8.1f %8.1f" % (name, c2, dc2))

print("\n  Physical meaning of I:")
print("    I = total aggregated DE flux from z_form to z_obs")
print("    I_host - I_MW = EXCESS DE production of host vs MW")
print("    This excess * aggregation_generations = net mass step effect")
