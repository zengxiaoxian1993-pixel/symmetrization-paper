"""
Paper figures v3 — following the proven style of fig2_pantheon_hubble.png.
Figure 1: DES Hubble diagram (scatter + model curves) + residual panel
Figure 2: BAO deviation bar chart
Figure 3: Comprehensive score bar chart
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams.update({'font.size': 10, 'font.family': 'serif',
                             'axes.linewidth': 1.2, 'figure.dpi': 200})

from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp

c_km=299792.458; D0=0.296; Neff=3.046; H0_FID=67.4
ALPHA_SYM=0.6898; A_init=ALPHA_SYM/np.sqrt(2)
ALPHA_SALT=0.146; BETA_SALT=3.12
K_AT=0.45; K_B=0.007; K_C=-0.018

def H_bg(zv):
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff); OL=1-D0-Or
    return np.sqrt(D0*(1+zv)**3+Or*(1+zv)**4+OL)

def solve_A(z_form,z_obs):
    if z_form<=z_obs+0.001: return A_init
    def rhs(z,y):
        A=max(min(float(y[0]),1.0),1e-15); return [-A*(1-A)/((1+z)*H_bg(z))]
    npts=max(int((z_form-z_obs)*100),50)
    sol=solve_ivp(rhs,(z_form,z_obs),[A_init],t_eval=np.linspace(z_form,z_obs,npts),
                  method='RK45',max_step=0.5,rtol=1e-10,atol=1e-13)
    return float(sol.y[0][-1]) if (sol.success and len(sol.y[0])>1) else A_init

def S_eff(A): A=max(min(float(A),1.0),1e-15); return (1-A)/A
def z_form_downsizing(logM): return np.clip(10**(0.72*(logM-10.0)+0.35),0.1,5.0)
logM_MW=10.5; z_form_MW=z_form_downsizing(logM_MW)
logMh_MW_val=11.5+1.3*(logM_MW-10.0)

def mu_lcdm(zv):
    h=H0_FID/100; Or=2.47e-5/h**2*(1+0.2271*Neff); OL=1-D0-Or
    zf=np.linspace(0.001,zv,300); E=np.sqrt(D0*(1+zf)**3+Or*(1+zf)**4+OL)
    dc=np.trapezoid(c_km/(E*H0_FID),zf)
    return 5*np.log10(max(dc*(1+zv),1e-10))+25

# ============ LOAD DATA ============
print("Loading DES...")
data_d=[]
vn=None; ih_d=None
with open(r'C:\Users\Administrator\Desktop\DES-SN5YR-main\4_DISTANCES_COVMAT\DES-Dovekie_Metadata.csv') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        p=line.split()
        if p[0]=='VARNAMES:': vn=p[1:]; ih_d={h:i for i,h in enumerate(vn)}; continue
        if p[0].startswith('SN:') and ih_d is not None:
            vals=p[1:]
            if len(vals)<len(vn): continue
            try:
                z=float(vals[ih_d['zHD']]); mB=float(vals[ih_d['mB']])
                x1=float(vals[ih_d['x1']]); c=float(vals[ih_d['c']])
                host=float(vals[ih_d['HOST_LOGMASS']]); mu_err=float(vals[ih_d['MUERR']])
                if z>0.01 and host>5 and mu_err>0 and mu_err<2: data_d.append((z,mB,x1,c,host,mu_err))
            except: continue
data_d=np.array(data_d)
z_d=data_d[:,0]; host_d=data_d[:,4]; err_d=data_d[:,5]; N=len(z_d)
mu_tripp=data_d[:,1]+ALPHA_SALT*data_d[:,2]-BETA_SALT*data_d[:,3]
mu_mod=np.array([mu_lcdm(z) for z in z_d])
res_raw=mu_tripp-mu_mod

print("Loading Pantheon+...")
data_p=[]
with open(r'C:\Users\Administrator\Desktop\pantheon_plus.dat') as f:
    hdr=f.readline().split(); ih={h:i for i,h in enumerate(hdr)}
    for line in f:
        p=line.split()
        try:
            z=float(p[ih['zHD']]); mB=float(p[ih['mB']])
            x1=float(p[ih['x1']]); c=float(p[ih['c']])
            host=float(p[ih['HOST_LOGMASS']]); mu_err=float(p[ih['MU_SH0ES_ERR_DIAG']])
            if z>0.01 and host>5 and mu_err>0 and mu_err<2: data_p.append((z,mB,x1,c,host,mu_err))
        except: continue
data_p=np.array(data_p)
zp=data_p[:,0]; hp=data_p[:,4]; ep=data_p[:,5]; Np=len(data_p)
mu_tripp_p=data_p[:,1]+ALPHA_SALT*data_p[:,2]-BETA_SALT*data_p[:,3]
mu_mod_p=np.array([mu_lcdm(z) for z in zp])
res_raw_p=mu_tripp_p-mu_mod_p

# Compute features for both
print("Computing features...")
ATd=np.zeros(N); Cd=np.zeros(N); Bd=np.zeros(N)
for i in range(N):
    ATd[i]=S_eff(solve_A(z_form_MW,z_d[i]))
    zf_h=max(z_form_downsizing(host_d[i]),z_d[i]+0.01); Cd[i]=1.0/max(zf_h,0.1)
    Bd[i]=(11.5+1.3*(host_d[i]-10.0))-logMh_MW_val
corr_d=K_AT*ATd+K_B*Bd+K_C*Cd

ATp=np.zeros(Np); Cp=np.zeros(Np); Bp=np.zeros(Np)
for i in range(Np):
    ATp[i]=S_eff(solve_A(z_form_MW,zp[i]))
    zf_h=max(z_form_downsizing(hp[i]),zp[i]+0.01); Cp[i]=1.0/max(zf_h,0.1)
    Bp[i]=(11.5+1.3*(hp[i]-10.0))-logMh_MW_val
corr_p=K_AT*ATp+K_B*Bp+K_C*Cp

# ================================================================
# FIGURE 1: DES Hubble Diagram (matching fig2_pantheon_hubble style)
# ================================================================
fig1,(ax_top,ax_bot)=plt.subplots(2,1,figsize=(12,9),
    gridspec_kw={'height_ratios':[3,1]},sharex=True)

# Model curve
z_fine=np.linspace(0.01,max(z_d)*1.05,300)
mu_fine=np.array([mu_lcdm(z) for z in z_fine])

# Top: Hubble diagram
ax_top.scatter(z_d,mu_tripp,s=0.5,c='gray',alpha=0.4,
               label='DES-SN5YR (%d SNe)'%N,zorder=1)
ax_top.plot(z_fine,mu_fine,'b-',lw=2.5,label='LCDM ($D_0$=0.296, $H_0$=67.4)',zorder=3)
ax_top.set_ylabel('Distance Modulus $\\mu$ [mag]',fontsize=13)
ax_top.set_title('DES-SN5YR Hubble Diagram',fontsize=14)
ax_top.legend(fontsize=11,loc='lower right')
ax_top.set_xscale('log')
ax_top.grid(True,alpha=0.3)

# Bottom: residuals — split by host mass
mask_hi_d=host_d>=10.0; mask_lo_d=host_d<10.0
ax_bot.scatter(z_d[mask_lo_d],res_raw[mask_lo_d],s=0.5,c='steelblue',alpha=0.3,
               label='Low-mass (log M* < 10)')
ax_bot.scatter(z_d[mask_hi_d],res_raw[mask_hi_d],s=0.5,c='crimson',alpha=0.3,
               label='High-mass (log M* >= 10)')
ax_bot.axhline(0,color='k',ls='-',lw=0.8)
ax_bot.set_xlabel('Redshift $z$',fontsize=13)
ax_bot.set_ylabel('$\\Delta\\mu$ [mag]',fontsize=13)
ax_bot.legend(fontsize=10,loc='upper right',markerscale=10)

# Mass step annotation
w_d=1.0/err_d**2
step_raw=(np.average(res_raw[mask_hi_d],weights=w_d[mask_hi_d])-
          np.average(res_raw[mask_lo_d],weights=w_d[mask_lo_d]))
step_corr=(np.average((res_raw+corr_d)[mask_hi_d],weights=w_d[mask_hi_d])-
           np.average((res_raw+corr_d)[mask_lo_d],weights=w_d[mask_lo_d]))
ax_bot.text(0.02,0.95,'Raw mass step: %+.3f mag\nCorrected: %+.3f mag'%(step_raw,step_corr),
            transform=ax_bot.transAxes,fontsize=10,va='top',
            bbox=dict(boxstyle='round',facecolor='wheat',alpha=0.8))

ax_bot.set_xscale('log')
ax_bot.grid(True,alpha=0.3)

plt.tight_layout()
fig1.savefig(r'C:\Users\Administrator\Desktop\最终成果\01_主论文\fig1_des_hubble.png',
             dpi=200,bbox_inches='tight')
plt.close()
print("Figure 1 (DES Hubble) saved")

# ================================================================
# FIGURE 2: Pantheon+ Hubble Diagram (cross-validation)
# ================================================================
fig2,(ax_top2,ax_bot2)=plt.subplots(2,1,figsize=(12,9),
    gridspec_kw={'height_ratios':[3,1]},sharex=True)

z_fine2=np.linspace(0.01,2.5,300)
mu_fine2=np.array([mu_lcdm(z) for z in z_fine2])

ax_top2.scatter(zp,mu_tripp_p,s=0.5,c='gray',alpha=0.4,
                label='Pantheon+ raw mB (%d SNe)'%Np,zorder=1)
ax_top2.plot(z_fine2,mu_fine2,'b-',lw=2.5,label='LCDM ($D_0$=0.296, $H_0$=67.4)',zorder=3)
ax_top2.set_ylabel('Distance Modulus $\\mu$ [mag]',fontsize=13)
ax_top2.set_title('Pantheon+ Hubble Diagram (cross-validation)',fontsize=14)
ax_top2.legend(fontsize=11,loc='lower right')
ax_top2.set_xscale('log'); ax_top2.grid(True,alpha=0.3)

mask_hi_p=hp>=10.0; mask_lo_p=hp<10.0
ax_bot2.scatter(zp[mask_lo_p],res_raw_p[mask_lo_p],s=0.3,c='steelblue',alpha=0.3,
                label='Low-mass')
ax_bot2.scatter(zp[mask_hi_p],res_raw_p[mask_hi_p],s=0.3,c='crimson',alpha=0.3,
                label='High-mass')
ax_bot2.axhline(0,color='k',ls='-',lw=0.8)
ax_bot2.set_xlabel('Redshift $z$',fontsize=13)
ax_bot2.set_ylabel('$\\Delta\\mu$ [mag]',fontsize=13)
ax_bot2.legend(fontsize=10,loc='upper right',markerscale=10)

wp=1.0/ep**2
step_raw_p=(np.average(res_raw_p[mask_hi_p],weights=wp[mask_hi_p])-
            np.average(res_raw_p[mask_lo_p],weights=wp[mask_lo_p]))
step_corr_p=(np.average((res_raw_p+corr_p)[mask_hi_p],weights=wp[mask_hi_p])-
             np.average((res_raw_p+corr_p)[mask_lo_p],weights=wp[mask_lo_p]))
ax_bot2.text(0.02,0.95,'Raw mass step: %+.3f mag\nCorrected: %+.3f mag'%(step_raw_p,step_corr_p),
             transform=ax_bot2.transAxes,fontsize=10,va='top',
             bbox=dict(boxstyle='round',facecolor='wheat',alpha=0.8))
ax_bot2.set_xscale('log'); ax_bot2.grid(True,alpha=0.3)

plt.tight_layout()
fig2.savefig(r'C:\Users\Administrator\Desktop\最终成果\01_主论文\fig2_pantheon_hubble_v2.png',
             dpi=200,bbox_inches='tight')
plt.close()
print("Figure 2 (Pantheon+ Hubble) saved")

# ================================================================
# FIGURE 3: Comprehensive score bar chart
# ================================================================
fig3,ax=plt.subplots(figsize=(18,5))

# All categories in one row
cats=['DES\n$\\Delta\\chi^2$','Pantheon+\n$\\Delta\\chi^2$','Union3\n$\\Delta\\chi^2$',
      'DESI Y1\nBAO $\\Delta\\chi^2$','DESI DR2\nBAO $\\Delta\\chi^2$',
      'vs $\\Lambda$CDM\n$\\Delta$BIC','vs EFT+$\\gamma$\n$\\Delta$BIC']
vals=[298.9,80.3,409.4,6.7,15.9,363,153]
colors=['steelblue','coral','seagreen','mediumpurple','darkviolet','crimson','darkorange']
bars=ax.bar(range(7),vals,color=colors,alpha=0.85,width=0.6,edgecolor='white')
for b,v in zip(bars,vals):
    offset=max(vals)*0.02
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+offset,
            ('%.1f'%v) if v<100 else ('+%d'%v),ha='center',fontsize=11,fontweight='bold')
ax.set_xticks(range(7)); ax.set_xticklabels(cats,fontsize=9)
ax.set_ylabel('$\\Delta\\chi^2$ / $\\Delta$BIC')
ax.set_title('Symmetrization Performance (0 free parameters on SN)',fontsize=13)
ax.axhline(0,color='gray',ls='-',alpha=0.3)

plt.tight_layout()
fig3.savefig(r'C:\Users\Administrator\Desktop\最终成果\01_主论文\fig3_score_bars.png',
             dpi=200,bbox_inches='tight')
plt.close()
print("Figure 3 (score bars) saved")

print("\nAll figures generated.")
