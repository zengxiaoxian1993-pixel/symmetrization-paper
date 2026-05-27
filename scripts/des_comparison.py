"""
DES-SN5YR comparison at H0=67.4: null vs EFT vs Symm.
"""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import interp1d
from scipy.optimize import minimize

c_km=299792.458; D0=0.30; Neff=3.046; H0_FID=67.4
ALPHA_SALT=0.146; BETA_SALT=3.12
ALPHA_SYM=0.69; A_init_sym=ALPHA_SYM/np.sqrt(2)
ombh2=0.0224; R_c=3*ombh2/(4*2.47e-5)
K_AT=0.45; K_B=0.007; K_C=-0.018

# ============================================================
# Load DES-SN5YR metadata
# ============================================================
print('Loading DES-SN5YR...')
data_d=[]
vn=None; ih=None
with open('DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        parts=line.split()
        if parts[0]=='VARNAMES:': vn=parts[1:]; ih={h:i for i,h in enumerate(vn)}; continue
        if parts[0].startswith('SN:') and ih is not None:
            vals=parts[1:]
            if len(vals)<len(vn): continue
            try:
                z=float(vals[ih['zHD']]); mB=float(vals[ih['mB']])
                x1=float(vals[ih['x1']]); c=float(vals[ih['c']])
                host=float(vals[ih['HOST_LOGMASS']]); mu_err=float(vals[ih['MUERR']])
                if z>0.01 and host>5 and mu_err>0 and mu_err<2:
                    data_d.append((z,mB,x1,c,host,mu_err))
            except: continue
data_d=np.array(data_d); N_des=len(data_d)
z_des=data_d[:,0]; host_des=data_d[:,4]; err_des=data_d[:,5]
w_des=1.0/err_des**2
mu_tripp_d=data_d[:,1]+ALPHA_SALT*data_d[:,2]-BETA_SALT*data_d[:,3]
print(f'  {N_des} SNe')

# ============================================================
# mu_lcdm
# ============================================================
def mu_lcdm(zv):
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff); Ok=1-D0-Or
    zf=np.linspace(0.001,zv,300); E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+Ok)
    dc=np.trapezoid(c_km/(E*H0_FID),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25

mu_lcdm_arr=np.array([mu_lcdm(z) for z in z_des])
res_null=mu_tripp_d-mu_lcdm_arr
def chi2_marg(d,wt):
    W=wt.sum(); Wd=np.sum(wt*d); Wdd=np.sum(wt*d**2); return Wdd-Wd**2/W
chi2_null_sn=chi2_marg(res_null,w_des)
print(f'  SN null: {chi2_null_sn:.1f}')

# ============================================================
# Symm AT,B,C
# ============================================================
def solve_A_global():
    Or=2.47e-5/(H0_FID/100)**2*(1+0.2271*Neff); OL=1-D0-Or
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A=max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    sol=solve_ivp(rhs,(1000,0.001),[A_init_sym],t_eval=np.linspace(1000,0.001,5000),
                  method='RK45',max_step=2.0,rtol=1e-9,atol=1e-12)
    return interp1d(sol.t[::-1],sol.y[0][::-1],fill_value='extrapolate')
A_g=solve_A_global()

def solve_A_host(z_form,z_obs):
    Or=2.47e-5/(H0_FID/100)**2*(1+0.2271*Neff); OL=1-D0-Or
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A=max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    npts=max(int((z_form-z_obs)*100),50)
    sol=solve_ivp(rhs,(z_form,z_obs),[A_init_sym],t_eval=np.linspace(z_form,z_obs,npts),
                  method='RK45',max_step=0.5,rtol=1e-10,atol=1e-13)
    return (sol.t,sol.y[0]) if sol.success and len(sol.y[0])>1 else (None,None)

def S_eff(A): Av=max(min(float(A),1.0),1e-15); return (1-Av)/Av
def z_form_downsizing(logM): return np.clip(10**(0.72*(logM-10.0)+0.35),0.1,5.0)
logM_MW=10.5; logMh_MW=11.5+1.3*(logM_MW-10.0); z_form_MW=z_form_downsizing(logM_MW)

print('Computing AT,B,C...')
AT=np.zeros(N_des); B=np.zeros(N_des); C=np.zeros(N_des)
for i in range(N_des):
    zf_mw=max(z_form_MW,z_des[i]+0.01); za,Aa=solve_A_host(zf_mw,z_des[i])
    AT[i]=S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(A_g(z_des[i])))
    B[i]=(11.5+1.3*(host_des[i]-10.0))-logMh_MW
    zf_h=max(z_form_downsizing(host_des[i]),z_des[i]+0.01); C[i]=1.0/max(zf_h,0.1)
corr_symm=K_AT*AT+K_B*B+K_C*C
chi2_symm_sn=chi2_marg(res_null+corr_symm,w_des)
print(f'  Symm SN: {chi2_symm_sn:.1f}  Dchi2={chi2_null_sn-chi2_symm_sn:.1f}')

# ============================================================
# BAO
# ============================================================
bao_data=[]
with open('03_观测数据/desi_y1_mean.txt') as f:
    for line in f:
        if line.startswith('#'): continue
        p=line.split()
        if len(p)==3: bao_data.append((float(p[0]),float(p[1]),p[2]))
bao_cov=np.loadtxt('03_观测数据/BAO-.txt'); bao_inv=np.linalg.inv(bao_cov)
bao_z=np.array([d[0] for d in bao_data]); bao_val=np.array([d[1] for d in bao_data])
bao_type=[d[2] for d in bao_data]
Or_std=2.47e-5/(H0_FID/100)**2*(1+0.2271*Neff); Ok_std=1-D0-Or_std

def r_s_std():
    def E_fn(z): return np.sqrt(D0*(1+z)**3+Or_std*(1+z)**4+Ok_std)
    val,_=quad(lambda z:1.0/(np.sqrt(3*(1+R_c/(1+z)))*E_fn(z)),1060,1e6,limit=300)
    return c_km/H0_FID*val
rs_val=r_s_std()

def bao_chi2_fn(E_interp):
    pred=np.zeros(len(bao_z))
    for i,z in enumerate(bao_z):
        zf=np.linspace(0.001,z,300)
        dc=np.trapezoid(c_km/(E_interp(zf)*H0_FID),zf)
        DH=c_km/(H0_FID*E_interp(z))
        if bao_type[i]=='DM_over_rs': pred[i]=dc/rs_val
        elif bao_type[i]=='DH_over_rs': pred[i]=DH/rs_val
        else: pred[i]=(z*dc**2*DH)**(1./3.)/rs_val
    d=pred-bao_val; return float(d@bao_inv@d)

# Standard LCDM
def E_std(z): return np.sqrt(D0*(1+z)**3+Or_std*(1+z)**4+Ok_std)
zf=np.linspace(0.001,3.0,2000); E_std_i=interp1d(zf,E_std(zf),fill_value='extrapolate')
chi2_null_bao=bao_chi2_fn(E_std_i)

# A-field coupled g=2-A/A0
A0_val=A_g(0.0)
def E_coup_arr(zv):
    Av=np.maximum(np.minimum(A_g(zv),1.0),1e-15); gA=2.0-Av/A0_val
    return np.sqrt(D0*(1+zv)**3+Or_std*(1+zv)**4+Ok_std*gA)
E_coup_i=interp1d(zf,E_coup_arr(zf),fill_value='extrapolate')
chi2_symm_bao=bao_chi2_fn(E_coup_i)
print(f'  BAO null: {chi2_null_bao:.1f}  BAO Symm: {chi2_symm_bao:.1f}')

# ============================================================
# EFT
# ============================================================
print('--- EFT joint fit ---')
def mu_eft(zv,w0,wa):
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff); Ok=1-D0-Or
    zf=np.linspace(0.001,zv,300)
    rde=(1+zf)**(3*(1+w0+wa))*np.exp(-3*wa*zf/(1+zf))
    E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+Ok*rde)
    dc=np.trapezoid(c_km/(E*H0_FID),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25
def E_at_z(z,w0,wa):
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff); Ok=1-D0-Or
    rde=(1+z)**(3*(1+w0+wa))*np.exp(-3*wa*z/(1+z))
    return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+Ok*rde)
def r_s_eft(w0,wa):
    val,_=quad(lambda z:1./(np.sqrt(3*(1+R_c/(1+z)))*E_at_z(z,w0,wa)),1060,1e6,limit=300)
    return c_km/H0_FID*val
def bao_eft(w0,wa):
    rs_v=r_s_eft(w0,wa); pred=np.zeros(len(bao_z))
    for i,z in enumerate(bao_z):
        dc,_=quad(lambda zp:1./E_at_z(zp,w0,wa),0.001,z,limit=200); dc*=c_km/H0_FID
        DH=c_km/(H0_FID*E_at_z(z,w0,wa))
        if bao_type[i]=='DM_over_rs': pred[i]=dc/rs_v
        elif bao_type[i]=='DH_over_rs': pred[i]=DH/rs_v
        else: pred[i]=(z*dc**2*DH)**(1./3.)/rs_v
    d=pred-bao_val; return float(d@bao_inv@d)

def joint_eft(theta):
    w0,wa=theta
    if w0<-3 or w0>1 or wa<-5 or wa>5: return 1e10
    mu_e=np.array([mu_eft(z,w0,wa) for z in z_des])
    c2_sn=chi2_marg(mu_tripp_d-mu_e,w_des); c2_bao=bao_eft(w0,wa)
    return c2_sn+c2_bao

best=np.inf; bt=None
for w0i,wai in [(-1,0),(-0.95,-0.2),(-1.05,0.2),(-0.9,-0.5),(-1.1,0.5),(-1,0.3),(-1,-0.3)]:
    r=minimize(joint_eft,[w0i,wai],method='Nelder-Mead',options={'maxiter':3000,'xatol':1e-5})
    if r.fun<best: best=r.fun; bt=r.x
w0_e,wa_e=bt
mu_e_arr=np.array([mu_eft(z,w0_e,wa_e) for z in z_des])
c2_eft_sn=chi2_marg(mu_tripp_d-mu_e_arr,w_des)
c2_eft_bao=bao_eft(w0_e,wa_e)

# EFT+gamma
step_ind=(host_des>=10.0).astype(float)
def joint_eftg(theta):
    w0,wa,g=theta
    if w0<-3 or w0>1 or wa<-5 or wa>5 or g<-0.3 or g>0.3: return 1e10
    mu_e=np.array([mu_eft(z,w0,wa) for z in z_des])
    c2_sn=chi2_marg(mu_tripp_d-mu_e+g*step_ind,w_des); c2_bao=bao_eft(w0,wa)
    return c2_sn+c2_bao
best3=np.inf; bt3=None
for w0i,wai,gi in [(-1,0,0.07),(-1.05,0.2,0.05),(-0.95,-0.2,0.08)]:
    r=minimize(joint_eftg,[w0i,wai,gi],method='Nelder-Mead',options={'maxiter':3000,'xatol':1e-5})
    if r.fun<best3: best3=r.fun; bt3=r.x
w0_g,wa_g,gam_g=bt3
mu_eg=np.array([mu_eft(z,w0_g,wa_g) for z in z_des])
c2_eftg_sn=chi2_marg(mu_tripp_d-mu_eg+gam_g*step_ind,w_des)
c2_eftg_bao=bao_eft(w0_g,wa_g)

# ============================================================
# Summary
# ============================================================
lnN=np.log(N_des+len(bao_z))
print('\n'+'='*70)
print(f'DES-SN5YR COMPARISON (H0={H0_FID}, D0={D0})')
print('='*70)
print(f'  {"Model":<30} {"SN":>8} {"BAO":>8} {"Total":>8} {"Npar":>5} {"BIC":>8}')
print(f'  {"-"*65}')
bic_null=chi2_null_sn+chi2_null_bao
bic_symm=chi2_symm_sn+chi2_symm_bao
bic_eft2=c2_eft_sn+c2_eft_bao+2*lnN
bic_eft3=c2_eftg_sn+c2_eftg_bao+3*lnN
print(f'  {"LCDM null":<30} {chi2_null_sn:>8.1f} {chi2_null_bao:>8.1f} {chi2_null_sn+chi2_null_bao:>8.1f} {0:>5} {bic_null:>8.1f}')
print(f'  {"EFT (w0,wa)":<30} {c2_eft_sn:>8.1f} {c2_eft_bao:>8.1f} {c2_eft_sn+c2_eft_bao:>8.1f} {2:>5} {bic_eft2:>8.1f}')
print(f'  {"EFT+gamma":<30} {c2_eftg_sn:>8.1f} {c2_eftg_bao:>8.1f} {c2_eftg_sn+c2_eftg_bao:>8.1f} {3:>5} {bic_eft3:>8.1f}')
print(f'  {"Symm AT+B+C + A-coupling":<30} {chi2_symm_sn:>8.1f} {chi2_symm_bao:>8.1f} {chi2_symm_sn+chi2_symm_bao:>8.1f} {0:>5} {bic_symm:>8.1f}')
print()
print(f'  DBIC Symm vs EFT(2par): {bic_eft2-bic_symm:.1f}')
print(f'  DBIC Symm vs EFT(3par): {bic_eft3-bic_symm:.1f}')
print(f'  Dchi2(Symm SN): {chi2_null_sn-chi2_symm_sn:.1f}')
print(f'  Dchi2(Symm BAO): {chi2_null_bao-chi2_symm_bao:.1f}')
print(f'  EFT params: w0={w0_e:.4f}, wa={wa_e:.4f}')
print(f'  EFT+gamma: w0={w0_g:.4f}, wa={wa_g:.4f}, gamma={gam_g:.4f}')

# Mass step
m_hi=host_des>=10; m_lo=host_des<10
s_null=np.average(res_null[m_hi],weights=w_des[m_hi])-np.average(res_null[m_lo],weights=w_des[m_lo])
s_symm=np.average((res_null+corr_symm)[m_hi],weights=w_des[m_hi])-np.average((res_null+corr_symm)[m_lo],weights=w_des[m_lo])
print(f'  Mass step: {s_null:+.4f} -> {s_symm:+.4f}')
