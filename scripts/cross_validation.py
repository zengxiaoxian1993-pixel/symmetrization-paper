"""
Cross-validation: Pantheon+ subsets + DES subsets.
All at D0=0.296, H0=67.4, alpha=0.6898.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, minimize_scalar

c_km=299792.458; Neff=3.046; H0_FID=67.4; D0=0.296
ALPHA_SALT=0.146; BETA_SALT=3.12
ALPHA_SYM=0.6898; A_init=ALPHA_SYM/np.sqrt(2)
K_AT=0.45; K_B=0.007; K_C=-0.018

# Load Pantheon+ with IDSURVEY
print('Loading data...')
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
data_p=np.array(data_p); surv_p=np.array(surv_p); Np=len(data_p)

# Load DES
data_d=[]
with open('DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        p=line.split()
        if p[0]=='VARNAMES:':
            vn=p[1:]; ih_d={h:i for i,h in enumerate(vn)}; continue
        if p[0].startswith('SN:') and 'ih_d' in dir():
            vals=p[1:]
            try:
                z=float(vals[ih_d['zHD']]); mB=float(vals[ih_d['mB']])
                x1=float(vals[ih_d['x1']]); c=float(vals[ih_d['c']])
                host=float(vals[ih_d['HOST_LOGMASS']]); mu_err=float(vals[ih_d['MUERR']])
                if z>0.01 and host>5 and mu_err>0 and mu_err<2: data_d.append((z,mB,x1,c,host,mu_err))
            except: continue
data_d=np.array(data_d); Nd=len(data_d)
print(f'  Pantheon+: {Np}, DES: {Nd}')

# Common functions
def mu_lcdm(zv):
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff); Ok=1-D0-Or
    zf=np.linspace(0.001,zv,300); E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+Ok)
    dc=np.trapezoid(c_km/(E*H0_FID),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25

def chi2_marg(d,wt):
    W=wt.sum(); Wd=np.sum(wt*d); Wdd=np.sum(wt*d**2); return Wdd-Wd**2/W

def make_A_interp():
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff); OL=1-D0-Or
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A=max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    sol=solve_ivp(rhs,(1000,0.001),[A_init],t_eval=np.linspace(1000,0.001,5000),
                  method='RK45',max_step=2.0,rtol=1e-9,atol=1e-12)
    return interp1d(sol.t[::-1],sol.y[0][::-1],fill_value='extrapolate')

def S_eff(A): Av=max(min(float(A),1.0),1e-15); return (1-Av)/Av
def z_form_downsizing(logM): return np.clip(10**(0.72*(logM-10.0)+0.35),0.1,5.0)
logM_MW=10.5; logMh_MW=11.5+1.3*(logM_MW-10.0); z_form_MW=z_form_downsizing(logM_MW)

Ag=make_A_interp()

def compute_features(z_arr,host_arr):
    N=len(z_arr); AT=np.zeros(N); B=np.zeros(N); C=np.zeros(N)
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff); OL=1-D0-Or
    def solve_A_host(z_form,z_obs):
        def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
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

def test_subset(z_arr,host_arr,err_arr,mu_tripp):
    N=len(z_arr); w=1.0/err_arr**2
    mu_arr=np.array([mu_lcdm(z) for z in z_arr])
    res=mu_tripp-mu_arr
    c2_null=chi2_marg(res,w)
    AT,B,C=compute_features(z_arr,host_arr)
    corr_full=K_AT*AT+K_B*B+K_C*C
    c2_full=chi2_marg(res+corr_full,w)
    m_hi=host_arr>=10; m_lo=host_arr<10
    step_null=np.average(res[m_hi],weights=w[m_hi])-np.average(res[m_lo],weights=w[m_lo])
    step_corr=np.average((res+corr_full)[m_hi],weights=w[m_hi])-np.average((res+corr_full)[m_lo],weights=w[m_lo])
    def fit_BC(p): return chi2_marg(res+p[0]*B+p[1]*C,w)
    r_bc=minimize(fit_BC,[0.007,-0.018],method='Nelder-Mead')
    c2_bc_opt=r_bc.fun; K_Bf,K_Cf=r_bc.x
    def fit1(fn,K0):
        r=minimize_scalar(lambda k:chi2_marg(res+k*fn,w),bounds=(-0.5,0.5),method='bounded')
        return r.x,r.fun
    K_B1,c2_B1=fit1(B,0.01); K_C1,c2_C1=fit1(C,-0.02)
    # Placebo
    n_pl=50; dchi2_pl=np.zeros(n_pl)
    for j in range(n_pl):
        hs=host_arr.copy(); np.random.shuffle(hs)
        _,Bs2,Cs2=compute_features(z_arr,hs)
        def f(p): return chi2_marg(res+p[0]*Bs2+p[1]*Cs2,w)
        rp=minimize(f,[0.007,-0.018],method='Nelder-Mead')
        dchi2_pl[j]=c2_null-rp.fun
    p95=np.percentile(dchi2_pl,95)
    ratio=c2_null-c2_bc_opt; ratio/=p95 if p95>0 else 1
    return N,c2_null,c2_full,c2_bc_opt,step_null,step_corr,K_Bf,K_Cf,K_B1,K_C1,ratio

# Run all subsets
subsets = [
    ('Pantheon+ full',       np.ones(Np,bool)),
    ('  Foundation (z<0.1)', surv_p==150),
    ('  PH low-z (z<0.3)',   data_p[:,0]<0.3),
    ('  PH high-z (z>0.5)',  data_p[:,0]>0.5),
    ('DES-SN5YR full',       np.ones(Nd,bool)),
    ('  DES low-z (z<0.3)',  data_d[:,0]<0.3),
    ('  DES high-z (z>0.5)', data_d[:,0]>0.5),
]

results=[]
is_ph = [True,True,True,True,False,False,False]  # first 4 are Pantheon+, last 3 are DES
for idx,(name,mask) in enumerate(subsets):
    d=data_p[mask] if is_ph[idx] else data_d[mask]
    mt=d[:,1]+ALPHA_SALT*d[:,2]-BETA_SALT*d[:,3]
    N,cn,cf,cbc,stn,stc,kb,kc,kb1,kc1,rp=test_subset(d[:,0],d[:,4],d[:,5],mt)
    results.append((name,N,cn,cf,cbc,stn,stc,kb,kc,kb1,kc1,rp))

print()
print('CROSS-VALIDATION (D0=%.3f, H0=%.1f, a=%.4f)'%(D0,H0_FID,ALPHA_SYM))
print('%-30s %5s %8s %8s %7s %12s %7s %7s %7s'%(
    'Dataset','N','Null','Symm','Dchi2','Mass step','K_B','K_C','PlxP95'))
print('-'*95)
for name,N,cn,cf,cbc,stn,stc,kb,kc,kb1,kc1,rp in results:
    step_str='%+.4f->%+.4f'%(stn,stc)
    print('%-30s %5d %8.1f %8.1f %7.1f %12s %+7.4f %+7.4f %7.1fx'%(
        name,N,cn,cf,cn-cf,step_str,kb,kc,rp))

print()
kb_ok = all(r[7]>0 for r in results)
kc_ok = all(r[8]<0 for r in results)
pl_ok = all(r[10]>1 for r in results)
print('Sign consistency: K_B>0=%s, K_C<0=%s, Placebo>1x=%s'%(kb_ok,kc_ok,pl_ok))
if kb_ok and kc_ok: print('K_B>0 and K_C<0 in ALL 7 subsets!')
