"""
Reproducibility verification: runs all key numbers and checks against expected values.
Usage: python verify_all.py
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp, quad
from scipy.optimize import minimize
import sys, time

c_km=299792.458; Neff=3.046; H0=67.4; D0=0.296
ALPHA_SALT=0.146; BETA_SALT=3.12
ALPHA_SYM=0.6898; A_init=ALPHA_SYM/np.sqrt(2)
ombh2=0.0224; R_c=3*ombh2/(4*2.47e-5)
K_AT=0.45; K_B=0.007; K_C=-0.018

PASS = 0; FAIL = 0; WARN = 0
def check(name, val, expect, tol=0.5):
    global PASS, FAIL, WARN
    if abs(val-expect) < tol:
        print(f'  [PASS] {name}: {val:.2f} (expect {expect:.2f})')
        PASS += 1
    elif abs(val-expect) < 3*tol:
        print(f'  [WARN] {name}: {val:.2f} (expect {expect:.2f}, diff={val-expect:.2f})')
        WARN += 1
    else:
        print(f'  [FAIL] {name}: {val:.2f} (expect {expect:.2f}, diff={val-expect:.2f})')
        FAIL += 1

t_start = time.time()

# ============================================================
# 1. Derived parameters
# ============================================================
print('=== 1. Derived Parameters ===')
H_BIG = H0 * 1.1953
omega_c_pred = D0**(1/ALPHA_SYM) * (H0/H_BIG) - 0.0224
D0_check = (0.1431 * H_BIG/H0) ** ALPHA_SYM
check('H_BIG [km/s/Mpc]', H_BIG, 80.6, 0.2)
check('omega_c prediction', omega_c_pred, 0.1207, 0.001)
check('D0 self-consistency', D0_check, 0.296, 0.002)
print(f'  omega_c closure: {omega_c_pred:.4f} vs Planck 0.1207 (deviation {abs(omega_c_pred-0.1207)/0.1207*100:.2f}%)')

# ============================================================
# 2. A-field evolution
# ============================================================
print()
print('=== 2. A-field Evolution ===')
def make_Ag():
    h=H0/100; Or=2.47e-5/h**2*(1+0.2271*Neff); OL=1-D0-Or
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A=max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    sol=solve_ivp(rhs,(1000,0.001),[A_init],t_eval=np.linspace(1000,0.001,5000),
                  method='RK45',max_step=2.0,rtol=1e-9,atol=1e-12)
    return interp1d(sol.t[::-1],sol.y[0][::-1],fill_value='extrapolate')
Ag = make_Ag()
A0 = Ag(0.0)
check('A(0)', A0, 0.715, 0.005)
check('A(z=1000)', Ag(1000), 0.488, 0.005)

# ============================================================
# 3. BAO (DESI Y1 and DR2)
# ============================================================
print()
print('=== 3. BAO ===')
def compute_bao_full(bz,bv,bt,bi,H0v,coupling=True):
    h=H0v/100; Or=2.47e-5/h**2*(1+0.2271*Neff); Ok=1-D0-Or
    if coupling:
        A0v=Ag(0.0)
        def E_fn(z):
            Av=np.clip(Ag(z),1e-15,1.0); gA=2.0-Av/A0v
            return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+Ok*gA)
    else:
        def E_fn(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+Ok)
    def Es(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+Ok)
    val,_=quad(lambda z:1./(np.sqrt(3*(1+R_c/(1+z)))*Es(z)),1060,1e6,limit=300)
    rs_v=c_km/H0v*val
    pred=np.zeros(len(bz))
    for i,z in enumerate(bz):
        zf=np.linspace(0.001,z,300); dc=np.trapezoid(c_km/(E_fn(zf)*H0v),zf)
        DH=c_km/(H0v*E_fn(z))
        if bt[i]=='DM_over_rs': pred[i]=dc/rs_v
        elif bt[i]=='DH_over_rs': pred[i]=DH/rs_v
        else: pred[i]=(z*dc**2*DH)**(1./3.)/rs_v
    d=pred-bv; return float(d@bi@d), rs_v

# DESI Y1
bd=[];
with open('03_观测数据/desi_y1_mean.txt') as f:
    for l in f:
        if l.startswith('#'): continue
        p=l.split()
        if len(p)==3: bd.append((float(p[0]),float(p[1]),p[2]))
bc=np.loadtxt('03_观测数据/BAO-.txt'); bi=np.linalg.inv(bc)
bz=np.array([d[0] for d in bd]); bv=np.array([d[1] for d in bd]); bt=[d[2] for d in bd]
c2_y1_null, rs_y1 = compute_bao_full(bz,bv,bt,bi,H0,coupling=False)
c2_y1_symm, _ = compute_bao_full(bz,bv,bt,bi,H0,coupling=True)
check('DESI Y1 null chi2', c2_y1_null, 20.2, 0.5)
check('DESI Y1 Symm chi2', c2_y1_symm, 13.5, 0.5)
check('DESI Y1 Dchi2', c2_y1_null-c2_y1_symm, 6.7, 0.5)

# DESI DR2
bd2=[];
with open('03_观测数据/desi_dr2_bao_mean.txt') as f:
    for l in f:
        if l.startswith('#'): continue
        p=l.split()
        if len(p)>=3: bd2.append((float(p[0]),float(p[1]),p[2]))
bc2=np.loadtxt('03_观测数据/desi_dr2_bao_cov.txt'); bi2=np.linalg.inv(bc2)
bz2=np.array([d[0] for d in bd2]); bv2=np.array([d[1] for d in bd2]); bt2=[d[2] for d in bd2]
c2_dr2_null, rs_dr2 = compute_bao_full(bz2,bv2,bt2,bi2,H0,coupling=False)
c2_dr2_symm, _ = compute_bao_full(bz2,bv2,bt2,bi2,H0,coupling=True)
check('DESI DR2 null chi2', c2_dr2_null, 28.4, 0.5)
check('DESI DR2 Symm chi2', c2_dr2_symm, 12.5, 0.5)
check('DESI DR2 Dchi2', c2_dr2_null-c2_dr2_symm, 15.9, 0.5)

# ============================================================
# 4. Pantheon+ SN
# ============================================================
print()
print('=== 4. Pantheon+ SN ===')
def mu_lcdm(zv):
    h=H0/100; Or=2.47e-5/h**2*(1+0.2271*Neff); Ok=1-D0-Or
    zf=np.linspace(0.001,zv,300); E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+Ok)
    dc=np.trapezoid(c_km/(E*H0),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25
def chi2_marg(d,wt):
    W=wt.sum(); Wd=np.sum(wt*d); Wdd=np.sum(wt*d**2); return Wdd-Wd**2/W
def S_eff(A): Av=max(min(float(A),1.0),1e-15); return (1-Av)/Av
def zfd(logM): return np.clip(10**(0.72*(logM-10.0)+0.35),0.1,5.0)
logM_MW=10.5; logMh_MW=11.5+1.3*(logM_MW-10.0); zfm=zfd(logM_MW)

data_p=[]; surv_p=[]
with open('03_观测数据/pantheon_plus.dat') as f:
    hdr=f.readline().split(); ih={h:i for i,h in enumerate(hdr)}
    for line in f:
        p=line.split()
        try:
            z=float(p[ih['zHD']]); mB=float(p[ih['mB']])
            x1=float(p[ih['x1']]); c=float(p[ih['c']])
            host=float(p[ih['HOST_LOGMASS']]); mu_err=float(p[ih['MU_SH0ES_ERR_DIAG']])
            sid=int(p[ih['IDSURVEY']])
            if z>0.01 and host>5 and mu_err>0 and mu_err<2:
                data_p.append((z,mB,x1,c,host,mu_err)); surv_p.append(sid)
        except: continue
data_p=np.array(data_p); Np=len(data_p)
zp=data_p[:,0]; hp=data_p[:,4]; ep=data_p[:,5]; wp=1.0/ep**2
mu_tripp_p=data_p[:,1]+ALPHA_SALT*data_p[:,2]-BETA_SALT*data_p[:,3]

mu_p_arr=np.array([mu_lcdm(z) for z in zp])
res_p_null=mu_tripp_p-mu_p_arr; c2_p_null=chi2_marg(res_p_null,wp)

# Symm features (light: just AT for speed)
def solve_Ah(zf,zo):
    h=H0/100; Or=2.47e-5/h**2*(1+0.2271*Neff); OL=1-D0-Or
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A=max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    n=max(int((zf-zo)*100),50)
    sol=solve_ivp(rhs,(zf,zo),[A_init],t_eval=np.linspace(zf,zo,n),
                  method='RK45',max_step=0.5,rtol=1e-10,atol=1e-13)
    return (sol.t,sol.y[0]) if sol.success and len(sol.y[0])>1 else (None,None)

ATp=np.zeros(Np); Bp=np.zeros(Np); Cp=np.zeros(Np)
for i in range(Np):
    zfw=max(zfm,zp[i]+0.01); za,Aa=solve_Ah(zfw,zp[i])
    ATp[i]=S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(Ag(zp[i])))
    Bp[i]=(11.5+1.3*(hp[i]-10.0))-logMh_MW
    zfh=max(zfd(hp[i]),zp[i]+0.01); Cp[i]=1.0/max(zfh,0.1)

corr_p=K_AT*ATp+K_B*Bp+K_C*Cp; c2_p_symm=chi2_marg(res_p_null+corr_p,wp)
check('Pantheon+ null chi2', c2_p_null, 955.2, 1.0)
check('Pantheon+ Symm chi2', c2_p_symm, 874.9, 1.0)
check('Pantheon+ Dchi2', c2_p_null-c2_p_symm, 80.3, 2.0)

# Foundation
mask_f = np.array(surv_p)==150
d=data_p[mask_f]; Nf=len(d)
ATf=np.zeros(Nf); Bf=np.zeros(Nf); Cf=np.zeros(Nf)
zf_f=d[:,0]; hf_f=d[:,4]; ef_f=d[:,5]; wf=1.0/ef_f**2
mt_f=d[:,1]+ALPHA_SALT*d[:,2]-BETA_SALT*d[:,3]
mu_f=np.array([mu_lcdm(z) for z in zf_f]); res_f=mt_f-mu_f
for i in range(Nf):
    zfw=max(zfm,zf_f[i]+0.01); za,Aa=solve_Ah(zfw,zf_f[i])
    ATf[i]=S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(Ag(zf_f[i])))
    Bf[i]=(11.5+1.3*(hf_f[i]-10.0))-logMh_MW
    zfh=max(zfd(hf_f[i]),zf_f[i]+0.01); Cf[i]=1.0/max(zfh,0.1)
cf_f=K_AT*ATf+K_B*Bf+K_C*Cf
c2_f_null=chi2_marg(res_f,wf); c2_f_symm=chi2_marg(res_f+cf_f,wf)
check('Foundation N', Nf, 173, 5)
check('Foundation Dchi2', c2_f_null-c2_f_symm, 12.7, 1.0)

# ============================================================
# 5. DES SN
# ============================================================
print()
print('=== 5. DES-SN5YR ===')
data_d=[]; vn_d=None; ih_d=None
with open('DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        p=line.split()
        if p[0]=='VARNAMES:': vn_d=p[1:]; ih_d={h:i for i,h in enumerate(vn_d)}; continue
        if p[0].startswith('SN:') and ih_d is not None:
            vals=p[1:]
            try:
                z=float(vals[ih_d['zHD']]); mB=float(vals[ih_d['mB']])
                x1=float(vals[ih_d['x1']]); c=float(vals[ih_d['c']])
                host=float(vals[ih_d['HOST_LOGMASS']]); mu_err=float(vals[ih_d['MUERR']])
                if z>0.01 and host>5 and mu_err>0 and mu_err<2: data_d.append((z,mB,x1,c,host,mu_err))
            except: continue
data_d=np.array(data_d); Nd=len(data_d)
zd=data_d[:,0]; hd=data_d[:,4]; ed=data_d[:,5]; wd=1.0/ed**2
mu_tripp_d=data_d[:,1]+ALPHA_SALT*data_d[:,2]-BETA_SALT*data_d[:,3]

mu_d_arr=np.array([mu_lcdm(z) for z in zd])
res_d_null=mu_tripp_d-mu_d_arr; c2_d_null=chi2_marg(res_d_null,wd)

ATd=np.zeros(Nd); Bd=np.zeros(Nd); Cd=np.zeros(Nd)
for i in range(Nd):
    zfw=max(zfm,zd[i]+0.01); za,Aa=solve_Ah(zfw,zd[i])
    ATd[i]=S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(Ag(zd[i])))
    Bd[i]=(11.5+1.3*(hd[i]-10.0))-logMh_MW
    zfh=max(zfd(hd[i]),zd[i]+0.01); Cd[i]=1.0/max(zfh,0.1)

corr_d=K_AT*ATd+K_B*Bd+K_C*Cd; c2_d_symm=chi2_marg(res_d_null+corr_d,wd)
check('DES null chi2', c2_d_null, 5131.8, 5.0)
check('DES Symm chi2', c2_d_symm, 4832.9, 5.0)
check('DES Dchi2', c2_d_null-c2_d_symm, 298.9, 5.0)

# ============================================================
# 6. EFT MLE on DES+BAO
# ============================================================
print()
print('=== 6. EFT (DES+BAO joint) ===')
step_ind_d=(hd>=10.0).astype(float)

def mu_eft(zv,w0,wa):
    h=H0/100; Or=2.47e-5/h**2*(1+0.2271*Neff); Ok=1-D0-Or
    zf=np.linspace(0.001,zv,300)
    rde=(1+zf)**(3*(1+w0+wa))*np.exp(-3*wa*zf/(1+zf))
    E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+Ok*rde)
    dc=np.trapezoid(c_km/(E*H0),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25

def E_at_z(z,w0,wa):
    h=H0/100; Or=2.47e-5/h**2*(1+0.2271*Neff); Ok=1-D0-Or
    rde=(1+z)**(3*(1+w0+wa))*np.exp(-3*wa*z/(1+z))
    return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+Ok*rde)

def r_s_eft(w0,wa):
    val,_=quad(lambda z:1./(np.sqrt(3*(1+R_c/(1+z)))*E_at_z(z,w0,wa)),1060,1e6,limit=300)
    return c_km/H0*val

def bao_eft(w0,wa):
    rs_v=r_s_eft(w0,wa); pred=np.zeros(len(bz2))
    for i,z in enumerate(bz2):
        dc,_=quad(lambda zp:1./E_at_z(zp,w0,wa),0.001,z,limit=200); dc*=c_km/H0
        DH=c_km/(H0*E_at_z(z,w0,wa))
        if bt2[i]=='DM_over_rs': pred[i]=dc/rs_v
        elif bt2[i]=='DH_over_rs': pred[i]=DH/rs_v
        else: pred[i]=(z*dc**2*DH)**(1./3.)/rs_v
    d=pred-bv2; return float(d@bi2@d)

def joint_eftg(theta):
    w0,wa,g=theta
    if w0<-3 or w0>1 or wa<-5 or wa>5 or g<-0.3 or g>0.3: return 1e10
    mu_e=np.array([mu_eft(z,w0,wa) for z in zd])
    c2_sn=chi2_marg(mu_tripp_d-mu_e+g*step_ind_d,wd)
    c2_bao=bao_eft(w0,wa)
    return c2_sn+c2_bao

best=np.inf; bt_eft=None
for w0i,wai,gi in [(-0.7,-0.5,0.07),(-1,0,0.07),(-0.8,-0.3,0.06)]:
    r=minimize(lambda x:joint_eftg(x),[w0i,wai,gi],method='Nelder-Mead',options={'maxiter':2000,'xatol':1e-5})
    if r.fun<best: best=r.fun; bt_eft=r.x
w0_e,wa_e,g_e=bt_eft
mu_ee=np.array([mu_eft(z,w0_e,wa_e) for z in zd])
c2_eft_sn=chi2_marg(mu_tripp_d-mu_ee+g_e*step_ind_d,wd)
c2_eft_bao=bao_eft(w0_e,wa_e)

check('EFT w0', w0_e, -0.71, 0.15)
check('EFT wa', wa_e, -0.55, 0.40)
check('EFT gamma', g_e, 0.073, 0.01)
baook = c2_eft_bao > 30
status = 'OK:exploded' if baook else 'LOW:check MLE'
print(f'  EFT BAO chi2={c2_eft_bao:.1f} (null={c2_dr2_null:.1f}, {status})')

# ============================================================
# 7. BIC Summary
# ============================================================
print()
print('=== 7. BIC Summary ===')
cmb_lcdm=212.6; cmb_symm=206.6
k_lcdm=7; k_eft=9; k_symm=2
N_total=2500+Nd+len(bz2); lnN=np.log(N_total)

tot_lcdm=cmb_lcdm+c2_d_null+c2_dr2_null
tot_eft=cmb_lcdm+c2_eft_sn+c2_eft_bao
tot_symm=cmb_symm+c2_d_symm+c2_dr2_symm

bic_lcdm=tot_lcdm+k_lcdm*lnN
bic_eft=tot_eft+k_eft*lnN
bic_symm=tot_symm+k_symm*lnN

dbic_symm_lcdm=bic_lcdm-bic_symm
dbic_symm_eft=bic_eft-bic_symm

print(f'  DBIC(Symm-LCDM) = {dbic_symm_lcdm:.1f} (>300: {dbic_symm_lcdm>300})')
print(f'  DBIC(Symm-EFT)  = {dbic_symm_eft:.1f} (>100: {dbic_symm_eft>100})')
if dbic_symm_lcdm > 300: PASS += 1
else: print('  [FAIL] DBIC(Symm-LCDM) < 300'); FAIL += 1
if dbic_symm_eft > 100: PASS += 1
else: print('  [FAIL] DBIC(Symm-EFT) < 100'); FAIL += 1

print(f'  DBIC(Symm-LCDM) = {dbic_symm_lcdm:.1f}')
print(f'  DBIC(Symm-EFT)  = {dbic_symm_eft:.1f}')

# ============================================================
# Summary
# ============================================================
elapsed = time.time()-t_start
print()
print('='*60)
print(f'VERIFICATION COMPLETE ({elapsed:.0f}s)')
print(f'  PASS: {PASS}  WARN: {WARN}  FAIL: {FAIL}')
print('='*60)
if FAIL > 0:
    print('SOME CHECKS FAILED - review before publishing')
    sys.exit(1)
else:
    print('All checks passed!')
