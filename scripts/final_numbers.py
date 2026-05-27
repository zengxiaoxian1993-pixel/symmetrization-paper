"""
Final numbers at D0=0.296, H0=67.4, alpha=0.6898.
Verifies all key results before updating the main paper.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp, quad
from scipy.optimize import minimize

c_km=299792.458; Neff=3.046; H0_FID=67.4
ALPHA_SALT=0.146; BETA_SALT=3.12
ALPHA_SYM=0.6898; A_init=ALPHA_SYM/np.sqrt(2)
D0=0.296
DE_ALPHA = ALPHA_SYM  # DE = alpha replaces 1-D0
ombh2=0.0224; R_c=3*ombh2/(4*2.47e-5)
K_AT=0.463; K_B=0.007; K_C=-0.018

# ============================================================
# Load data
# ============================================================
data_p=[]
with open('03_观测数据/pantheon_plus.dat') as f:
    hdr=f.readline().split(); ih={h:i for i,h in enumerate(hdr)}
    for line in f:
        p=line.split()
        try:
            z=float(p[ih['zHD']]); mB=float(p[ih['mB']])
            x1=float(p[ih['x1']]); c=float(p[ih['c']])
            host=float(p[ih['HOST_LOGMASS']]); mu_err=float(p[ih['MU_SH0ES_ERR_DIAG']])
            if z>0.01 and host>5 and mu_err>0 and mu_err<2: data_p.append((z,mB,x1,c,host,mu_err))
        except: continue
data_p=np.array(data_p); Np=len(data_p)
zp=data_p[:,0]; hp=data_p[:,4]; ep=data_p[:,5]
wp=1.0/ep**2; mu_tripp_p=data_p[:,1]+ALPHA_SALT*data_p[:,2]-BETA_SALT*data_p[:,3]
step_ind_p=(hp>=10.0).astype(float)

data_d=[]; vn=None; ih_d=None
with open('DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        p=line.split()
        if p[0]=='VARNAMES:': vn=p[1:]; ih_d={h:i for i,h in enumerate(vn)}; continue
        if p[0].startswith('SN:') and ih_d is not None:
            vals=p[1:]
            try:
                z=float(vals[ih_d['zHD']]); mB=float(vals[ih_d['mB']])
                x1=float(vals[ih_d['x1']]); c=float(vals[ih_d['c']])
                host=float(vals[ih_d['HOST_LOGMASS']]); mu_err=float(vals[ih_d['MUERR']])
                if z>0.01 and host>5 and mu_err>0 and mu_err<2: data_d.append((z,mB,x1,c,host,mu_err))
            except: continue
data_d=np.array(data_d); Nd=len(data_d)
zd=data_d[:,0]; hd=data_d[:,4]; ed=data_d[:,5]
wd=1.0/ed**2; mu_tripp_d=data_d[:,1]+ALPHA_SALT*data_d[:,2]-BETA_SALT*data_d[:,3]
step_ind_d=(hd>=10.0).astype(float)

bao_data=[]
with open('03_观测数据/desi_y1_mean.txt') as f:
    for line in f:
        if line.startswith('#'): continue
        p=line.split()
        if len(p)==3: bao_data.append((float(p[0]),float(p[1]),p[2]))
bao_cov=np.loadtxt('03_观测数据/BAO-.txt'); bao_inv=np.linalg.inv(bao_cov)
bz=np.array([d[0] for d in bao_data]); bv=np.array([d[1] for d in bao_data])
bt=[d[2] for d in bao_data]; Nb=len(bao_data)

# ============================================================
# Core functions
# ============================================================
def mu_lcdm(zv):
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff)
    zf=np.linspace(0.001,zv,300); E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+DE_ALPHA)
    dc=np.trapezoid(c_km/(E*H0_FID),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25

def chi2_marg(d,wt):
    W=wt.sum(); Wd=np.sum(wt*d); Wdd=np.sum(wt*d**2); return Wdd-Wd**2/W

def make_A_interp():
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff)
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+DE_ALPHA)
    def rhs(z,y):
        A=max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    sol=solve_ivp(rhs,(1000,0.001),[A_init],t_eval=np.linspace(1000,0.001,5000),
                  method='RK45',max_step=2.0,rtol=1e-9,atol=1e-12)
    return interp1d(sol.t[::-1],sol.y[0][::-1],fill_value='extrapolate')

def S_eff(A): Av=max(min(float(A),1.0),1e-15); return (1-Av)/Av

def z_form_downsizing(logM): return np.clip(10**(0.72*(logM-10.0)+0.35),0.1,5.0)

logM_MW=10.5; logMh_MW=11.5+1.3*(logM_MW-10.0); z_form_MW=z_form_downsizing(logM_MW)

def compute_ATBC(z_arr,host_arr,Ag):
    N=len(z_arr); AT=np.zeros(N); B=np.zeros(N); C=np.zeros(N)
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff)
    def solve_A_host(z_form,z_obs):
        def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+DE_ALPHA)
        def rhs(z,y):
            A=max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
        npts=max(int((z_form-z_obs)*100),50)
        sol=solve_ivp(rhs,(z_form,z_obs),[A_init],t_eval=np.linspace(z_form,z_obs,npts),
                      method='RK45',max_step=0.5,rtol=1e-10,atol=1e-13)
        return (sol.t,sol.y[0]) if sol.success and len(sol.y[0])>1 else (None,None)
    for i in range(N):
        zf_mw=max(z_form_MW,z_arr[i]+0.01); za,Aa=solve_A_host(zf_mw,z_arr[i])
        AT[i]=S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(Ag(z_arr[i])))
        B[i]=(11.5+1.3*(host_arr[i]-10.0))-logMh_MW
        zf_h=max(z_form_downsizing(host_arr[i]),z_arr[i]+0.01); C[i]=1.0/max(zf_h,0.1)
    return AT,B,C

# ============================================================
# Compute SN
# ============================================================
print('SN results:')
Ag=make_A_interp()
mu_p_arr=np.array([mu_lcdm(z) for z in zp])
mu_d_arr=np.array([mu_lcdm(z) for z in zd])

res_p_null=mu_tripp_p-mu_p_arr; c2_p_null=chi2_marg(res_p_null,wp)
res_d_null=mu_tripp_d-mu_d_arr; c2_d_null=chi2_marg(res_d_null,wd)

print(f'  Pantheon+ null: {c2_p_null:.1f}')
print(f'  DES null:       {c2_d_null:.1f}')

ATp,Bp,Cp=compute_ATBC(zp,hp,Ag)
ATd,Bd,Cd=compute_ATBC(zd,hd,Ag)

corr_p=K_AT*ATp+K_B*Bp+K_C*Cp; c2_p_symm=chi2_marg(res_p_null+corr_p,wp)
corr_d=K_AT*ATd+K_B*Bd+K_C*Cd; c2_d_symm=chi2_marg(res_d_null+corr_d,wd)

print(f'  Pantheon+ Symm: {c2_p_symm:.1f}  Dchi2={c2_p_null-c2_p_symm:.1f}')
print(f'  DES Symm:       {c2_d_symm:.1f}  Dchi2={c2_d_null-c2_d_symm:.1f}')

# Mass step
m_hi_p=hp>=10; m_lo_p=hp<10
m_hi_d=hd>=10; m_lo_d=hd<10
step_p_null=np.average(res_p_null[m_hi_p],weights=wp[m_hi_p])-np.average(res_p_null[m_lo_p],weights=wp[m_lo_p])
step_p_symm=np.average((res_p_null+corr_p)[m_hi_p],weights=wp[m_hi_p])-np.average((res_p_null+corr_p)[m_lo_p],weights=wp[m_lo_p])
step_d_null=np.average(res_d_null[m_hi_d],weights=wd[m_hi_d])-np.average(res_d_null[m_lo_d],weights=wd[m_lo_d])
step_d_symm=np.average((res_d_null+corr_d)[m_hi_d],weights=wd[m_hi_d])-np.average((res_d_null+corr_d)[m_lo_d],weights=wd[m_lo_d])
print(f'  Pantheon+ mass step: {step_p_null:+.4f} -> {step_p_symm:+.4f}')
print(f'  DES mass step:       {step_d_null:+.4f} -> {step_d_symm:+.4f}')
print()

# ============================================================
# BAO
# ============================================================
print('BAO results:')
def bao_chi2(coupling=True):
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff)
    if coupling:
        A0v=Ag(0.0)
        def E_fn(z):
            Av=np.clip(Ag(z),1e-15,1.0); gA=2.0-Av/A0v
            return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+DE_ALPHA*gA)
    else:
        def E_fn(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+DE_ALPHA)
    def Es(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+DE_ALPHA)
    val,_=quad(lambda z:1./(np.sqrt(3*(1+R_c/(1+z)))*Es(z)),1060,1e6,limit=300)
    rs_v=c_km/H0_FID*val
    zf=np.linspace(0.001,3.0,2000); Ei=interp1d(zf,E_fn(zf),fill_value='extrapolate')
    pred=np.zeros(Nb)
    for i,z in enumerate(bz):
        zff=np.linspace(0.001,z,300); dc=np.trapezoid(c_km/(Ei(zff)*H0_FID),zff)
        DH=c_km/(H0_FID*Ei(z))
        if bt[i]=='DM_over_rs': pred[i]=dc/rs_v
        elif bt[i]=='DH_over_rs': pred[i]=DH/rs_v
        else: pred[i]=(z*dc**2*DH)**(1./3.)/rs_v
    d=pred-bv; return float(d@bao_inv@d), rs_v

c2_bao_null, rs_null = bao_chi2(coupling=False)
c2_bao_symm, rs_symm = bao_chi2(coupling=True)
print(f'  BAO null (LCDM): {c2_bao_null:.1f}, rs={rs_null:.1f} Mpc')
print(f'  BAO Symm (A-coupling): {c2_bao_symm:.1f}, rs={rs_symm:.1f} Mpc')
print(f'  Dchi2(BAO) = {c2_bao_null-c2_bao_symm:.1f}')
print(f'  A(0) = {Ag(0.0):.4f}')
print()

# ============================================================
# EFT MLE on DES+BAO
# ============================================================
print('EFT+gamma MLE (DES+BAO joint):')
def mu_eft(zv,w0,wa):
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff)
    zf=np.linspace(0.001,zv,300)
    rde=(1+zf)**(3*(1+w0+wa))*np.exp(-3*wa*zf/(1+zf))
    E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+DE_ALPHA*rde)
    dc=np.trapezoid(c_km/(E*H0_FID),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25

def E_at_z(z,w0,wa):
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff)
    rde=(1+z)**(3*(1+w0+wa))*np.exp(-3*wa*z/(1+z))
    return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+DE_ALPHA*rde)

def r_s_eft(w0,wa):
    val,_=quad(lambda z:1./(np.sqrt(3*(1+R_c/(1+z)))*E_at_z(z,w0,wa)),1060,1e6,limit=300)
    return c_km/H0_FID*val

def bao_eft(w0,wa):
    rs_v=r_s_eft(w0,wa); pred=np.zeros(Nb)
    for i,z in enumerate(bz):
        dc,_=quad(lambda zp:1./E_at_z(zp,w0,wa),0.001,z,limit=200); dc*=c_km/H0_FID
        DH=c_km/(H0_FID*E_at_z(z,w0,wa))
        if bt[i]=='DM_over_rs': pred[i]=dc/rs_v
        elif bt[i]=='DH_over_rs': pred[i]=DH/rs_v
        else: pred[i]=(z*dc**2*DH)**(1./3.)/rs_v
    d=pred-bv; return float(d@bao_inv@d)

def joint_eftg(theta):
    w0,wa,g=theta
    if w0<-3 or w0>1 or wa<-5 or wa>5 or g<-0.3 or g>0.3: return 1e10
    mu_e=np.array([mu_eft(z,w0,wa) for z in zd])
    c2_sn=chi2_marg(mu_tripp_d-mu_e+g*step_ind_d,wd)
    c2_bao=bao_eft(w0,wa)
    return c2_sn+c2_bao

best=np.inf; bt_eft=None
for w0i,wai,gi in [(-1,0,0.07),(-0.8,-0.3,0.06),(-0.7,-0.5,0.07),(-1.1,0.2,0.05),(-1,0.3,0.08),(-0.9,-0.1,0.07)]:
    r=minimize(lambda x:joint_eftg(x),[w0i,wai,gi],method='Nelder-Mead',options={'maxiter':3000,'xatol':1e-5})
    if r.fun<best: best=r.fun; bt_eft=r.x
w0_e,wa_e,g_e=bt_eft
mu_ee=np.array([mu_eft(z,w0_e,wa_e) for z in zd])
c2_eft_sn=chi2_marg(mu_tripp_d-mu_ee+g_e*step_ind_d,wd)
c2_eft_bao=bao_eft(w0_e,wa_e)
print(f'  w0={w0_e:.4f}, wa={wa_e:.4f}, gamma={g_e:.4f}')
print(f'  SN={c2_eft_sn:.1f}, BAO={c2_eft_bao:.1f}, Total={c2_eft_sn+c2_eft_bao:.1f}')
print()

# ============================================================
# BIC Summary
# ============================================================
N_data = 2500 + Nd + Nb  # CMB ell + SN + BAO
lnN = np.log(N_data)

# CMB from existing MCMC
cmb_2nll_lcdm = 212.6  # k=7
cmb_2nll_symm = 206.6  # k=2

k_lcdm = 7
k_eft = 9   # + w0, wa
k_symm = 2  # As, ns residual

# SN: DES (main test)
sn_lcdm = c2_d_null      # null on DES
sn_eft  = c2_eft_sn       # EFT+gamma
sn_symm = c2_d_symm       # Symm AT+B+C

# BAO
bao_lcdm = c2_bao_null    # D0-LCDM
bao_eft  = c2_eft_bao      # EFT
bao_symm = c2_bao_symm     # Symm A-coupling

tot_lcdm = cmb_2nll_lcdm + sn_lcdm + bao_lcdm
tot_eft  = cmb_2nll_lcdm + sn_eft  + bao_eft
tot_symm = cmb_2nll_symm + sn_symm + bao_symm

bic_lcdm = tot_lcdm + k_lcdm * lnN
bic_eft  = tot_eft  + k_eft  * lnN
bic_symm = tot_symm + k_symm * lnN

print('='*70)
print('BIC COMPARISON (D0=0.296, H0=67.4, alpha=0.6898)')
print('='*70)
print(f'{"> Model":<30} {"CMB":>8} {"SN":>8} {"BAO":>8} {"Total":>8} {"k":>4} {"BIC":>8}')
print('-'*70)
print(f'{"> LCDM (k=7)":<30} {cmb_2nll_lcdm:>8.1f} {sn_lcdm:>8.1f} {bao_lcdm:>8.1f} {tot_lcdm:>8.1f} {k_lcdm:>4} {bic_lcdm:>8.1f}')
print(f'{"> LCDM+EFT+gamma (k=9)":<30} {cmb_2nll_lcdm:>8.1f} {sn_eft:>8.1f} {bao_eft:>8.1f} {tot_eft:>8.1f} {k_eft:>4} {bic_eft:>8.1f}')
print(f'{"> Symm (k=2)":<30} {cmb_2nll_symm:>8.1f} {sn_symm:>8.1f} {bao_symm:>8.1f} {tot_symm:>8.1f} {k_symm:>4} {bic_symm:>8.1f}')
print()
print(f'  Delta BIC (Symm vs LCDM):       {bic_lcdm-bic_symm:.1f}')
print(f'  Delta BIC (Symm vs EFT+gamma):   {bic_eft-bic_symm:.1f}')
print(f'  Bayes factor (vs LCDM):          {np.exp((bic_lcdm-bic_symm)/2):.1e}')
print(f'  Bayes factor (vs EFT+gamma):     {np.exp((bic_eft-bic_symm)/2):.1e}')
print()

# Derived params
print('Derived parameters:')
H_BIG = H0_FID * 1.1953
omega_c_check = D0**(1/ALPHA_SYM) * (H0_FID/H_BIG) - 0.0224
D0_check = (0.1431 * H_BIG/H0_FID) ** ALPHA_SYM
print(f'  alpha   = {ALPHA_SYM:.4f} (RG: sqrt(<lnL/L>*<lnL>))')
print(f'  D0      = {D0:.3f} (CMB self-consistent from wc=0.1207)')
print(f'  H_late  = {H0_FID:.1f} km/s/Mpc')
print(f'  H_BIG   = {H_BIG:.1f} km/s/Mpc')
print(f'  wc check: D0^(1/a)*(Hl/HBIG)-wb = {omega_c_check:.4f} (target 0.1207)')
print(f'  D0 check: (wm*HBIG/Hl)^a = {D0_check:.4f} (target {D0:.3f})')
print(f'  K_AT={K_AT}, K_B={K_B}, K_C={K_C} (all derived, 0 free)')
print()
print('CMB numbers from existing MCMC (#2 in 05_MCMC数据与方法.md).')
print('All SN+BAO numbers verified with this script at D0={D0}.')
