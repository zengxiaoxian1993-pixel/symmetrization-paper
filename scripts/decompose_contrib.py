"""
AT/B/C contribution decomposition for Pantheon+ and DES-SN5YR.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, minimize

c_km=299792.458; D0=0.30; Neff=3.046; ALPHA=0.69; A_init=ALPHA/np.sqrt(2)
ALPHA_SALT=0.146; BETA_SALT=3.12

def solve_A_global(H0=68.0):
    h=H0/100; Or=2.47e-5/h**2*(1+0.2271*Neff); OL=1-D0
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A=max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    sol=solve_ivp(rhs,(1000,0.001),[A_init],t_eval=np.linspace(1000,0.001,5000),method='RK45',max_step=2.0,rtol=1e-9,atol=1e-12)
    return sol.t[::-1],sol.y[0][::-1]
z_glbl,A_glbl=solve_A_global(); A_g=interp1d(z_glbl,A_glbl,fill_value='extrapolate')

def solve_A_host(z_form,z_obs,H0=68.0):
    h=H0/100; Or=2.47e-5/h**2*(1+0.2271*Neff); OL=1-D0
    def H(z): return np.sqrt(D0*(1+z)**3+Or*(1+z)**4+OL)
    def rhs(z,y):
        A=max(min(y[0],1.0),1e-15); return [-A*(1-A)/((1+z)*H(z))]
    npts=max(int((z_form-z_obs)*100),50)
    sol=solve_ivp(rhs,(z_form,z_obs),[A_init],t_eval=np.linspace(z_form,z_obs,npts),method='RK45',max_step=0.5,rtol=1e-10,atol=1e-13)
    if sol.success and len(sol.y[0])>1: return sol.t,sol.y[0]
    return None,None

def S_eff(A_val): A=max(min(float(A_val),1.0),1e-15); return (1-A)/A
def H_lcdm(zv,H0=68.0):
    h=H0/100; Or=2.47e-5/h**2*(1+0.2271*Neff)
    return np.sqrt(D0*(1+zv)**3+Or*(1+zv)**4+(1-D0))
def z_form_downsizing(logM): return np.clip(10**(0.72*(logM-10.0)+0.35),0.1,5.0)
logM_MW=10.5; logMh_MW=11.5+1.3*(logM_MW-10.0); z_form_MW=z_form_downsizing(logM_MW)

def mu_lcdm(zv):
    h=0.68; Or=2.47e-5/h**2*(1+0.2271*Neff)
    zf=np.linspace(0.001,zv,300); E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+(1-D0))
    dc=np.trapezoid(c_km/(E*68.0),zf); return 5*np.log10(max(dc*(1+zv),1e-10))+25

def chi2_marg(d,wt):
    W=np.sum(wt); Wd=np.sum(wt*d); Wdd=np.sum(wt*d**2); return Wdd-Wd**2/W

def load_pantheon():
    data=[]
    with open(r'C:\Users\Administrator\Desktop\pantheon_plus.dat') as f:
        header=f.readline().split(); idx={h:i for i,h in enumerate(header)}
        for line in f:
            parts=line.split()
            try:
                z=float(parts[idx['zHD']]); mB=float(parts[idx['mB']])
                x1=float(parts[idx['x1']]); c=float(parts[idx['c']])
                host=float(parts[idx['HOST_LOGMASS']]); mu_err=float(parts[idx['MU_SH0ES_ERR_DIAG']])
                if z>0.01 and host>5 and mu_err>0 and mu_err<2: data.append((z,mB,x1,c,host,mu_err))
            except: continue
    data=np.array(data)
    z_d=data[:,0]; res=data[:,1]+ALPHA_SALT*data[:,2]-BETA_SALT*data[:,3]-np.array([mu_lcdm(z) for z in z_d])
    w=1.0/data[:,5]**2
    AT=np.zeros(len(z_d)); B=np.zeros(len(z_d)); C=np.zeros(len(z_d))
    for i in range(len(z_d)):
        zf_mw=max(z_form_MW,z_d[i]+0.01); za,Aa=solve_A_host(zf_mw,z_d[i])
        AT[i]=S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(A_g(z_d[i])))
        B[i]=(11.5+1.3*(data[i,4]-10.0))-logMh_MW
        zf_h=max(z_form_downsizing(data[i,4]),z_d[i]+0.01); C[i]=1.0/max(zf_h,0.1)
    return res,w,AT,B,C,z_d,data[:,4]

def load_des():
    varnames=None; idx_des=None; des_rows=[]
    with open(r'C:\Users\Administrator\Desktop\DES-SN5YR-main\4_DISTANCES_COVMAT\DES-Dovekie_Metadata.csv') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            parts=line.split()
            if parts[0]=='VARNAMES:': varnames=parts[1:]; idx_des={h:i for i,h in enumerate(varnames)}; continue
            if parts[0].startswith('SN:') and idx_des is not None:
                vals=parts[1:]
                if len(vals)<len(varnames): continue
                try:
                    z=float(vals[idx_des['zHD']]); mB=float(vals[idx_des['mB']])
                    x1=float(vals[idx_des['x1']]); c=float(vals[idx_des['c']])
                    host=float(vals[idx_des['HOST_LOGMASS']]); mu_err=float(vals[idx_des['MUERR']])
                    if z>0.01 and host>5 and mu_err>0 and mu_err<2: des_rows.append((z,mB,x1,c,host,mu_err))
                except: continue
    data=np.array(des_rows)
    z_d=data[:,0]; res=data[:,1]+ALPHA_SALT*data[:,2]-BETA_SALT*data[:,3]-np.array([mu_lcdm(z) for z in z_d])
    w=1.0/data[:,5]**2
    AT=np.zeros(len(z_d)); B=np.zeros(len(z_d)); C=np.zeros(len(z_d))
    for i in range(len(z_d)):
        zf_mw=max(z_form_MW,z_d[i]+0.01); za,Aa=solve_A_host(zf_mw,z_d[i])
        AT[i]=S_eff(float(Aa[-1])) if (za is not None and len(Aa)>0) else S_eff(float(A_g(z_d[i])))
        B[i]=(11.5+1.3*(data[i,4]-10.0))-logMh_MW
        zf_h=max(z_form_downsizing(data[i,4]),z_d[i]+0.01); C[i]=1.0/max(zf_h,0.1)
    return res,w,AT,B,C,z_d,data[:,4]

print('Computing Pantheon+...')
res_p,w_p,AT_p,B_p,C_p,z_p,host_p = load_pantheon()
print('Computing DES...')
res_d,w_d,AT_d,B_d,C_d,z_d,host_d = load_des()

for label,res,w,AT,B,C,z,host in [('Pantheon+',res_p,w_p,AT_p,B_p,C_p,z_p,host_p),
                                     ('DES-SN5YR',res_d,w_d,AT_d,B_d,C_d,z_d,host_d)]:
    print('\n' + '='*60)
    print('%s: Dchi2 DECOMPOSITION' % label)
    print('='*60)

    null = chi2_marg(res,w)

    # Single component
    rAT=minimize_scalar(lambda K: chi2_marg(res+K*AT,w),bounds=(-5,5),method='bounded')
    rB=minimize_scalar(lambda K: chi2_marg(res+K*B,w),bounds=(-1,1),method='bounded')
    rC=minimize_scalar(lambda K: chi2_marg(res+K*C,w),bounds=(-1,1),method='bounded')
    dAT=null-rAT.fun; dB=null-rB.fun; dC=null-rC.fun
    print('  Alone:  AT=%5.1f  B=%5.1f  C=%5.1f' % (dAT,dB,dC))

    # Two component
    rAB=minimize(lambda p: chi2_marg(res+p[0]*AT+p[1]*B,w),[0.5,0.02],method='Nelder-Mead')
    rAC=minimize(lambda p: chi2_marg(res+p[0]*AT+p[1]*C,w),[0.5,-0.02],method='Nelder-Mead')
    rBC=minimize(lambda p: chi2_marg(res+p[0]*B+p[1]*C,w),[0.02,-0.02],method='Nelder-Mead')
    dAB=null-rAB.fun; dAC=null-rAC.fun; dBC=null-rBC.fun
    print('  Pairs:  AT+B=%5.1f  AT+C=%5.1f  B+C=%5.1f' % (dAB,dAC,dBC))

    # Full
    rABC=minimize(lambda p: chi2_marg(res+p[0]*AT+p[1]*B+p[2]*C,w),[0.5,0.02,-0.02],method='Nelder-Mead')
    dABC=null-rABC.fun
    K_AT,K_B,K_C = rABC.x
    print('  Full:   AT+B+C=%5.1f  (K_AT=%.4f K_B=%.4f K_C=%.4f)' % (dABC,K_AT,K_B,K_C))

    # Unique contributions
    uAT = dABC - dBC; uB = dABC - dAC; uC = dABC - dAB
    print()
    print('  UNIQUE (beyond other two):')
    print('    AT: %5.1f  (%2.0f%%)' % (uAT, 100*uAT/dABC if dABC>0 else 0))
    print('    B:  %5.1f  (%2.0f%%)' % (uB,  100*uB/dABC if dABC>0 else 0))
    print('    C:  %5.1f  (%2.0f%%)' % (uC,  100*uC/dABC if dABC>0 else 0))

    # Shared (overlap)
    shared = dAT + dB + dC - uAT - uB - uC
    # Actually shared = sum(pairs) - 2*full = dAB+dAC+dBC - 2*dABC (approximate)
    print('    Shared/overlap: ~%5.1f' % (dAB+dAC+dBC - 2*dABC))

    # Mass step
    m_hi=host>=10.0; m_lo=host<10.0
    def step(rr): return (np.average(rr[m_hi],weights=w[m_hi])-np.average(rr[m_lo],weights=w[m_lo]))
    step_raw=step(res)
    res_full=res+K_AT*AT+K_B*B+K_C*C
    step_corr=step(res_full)
    print()
    print('  Mass step: %+.4f -> %+.4f' % (step_raw, step_corr))
