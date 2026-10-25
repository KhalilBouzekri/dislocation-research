# Calcul des fonctions K de Ripley et de correlation de paires g(r)
# pour les paires (+,+), (+,-), (-,-), et trace des figures.
# A lancer dans le dossier contenant les 100 fichiers .dat.
import numpy as np, glob
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

L=1600.0; A=L*L
files=sorted(glob.glob('*.dat'))
h=8.0; r_grid=np.arange(2.0,402.0,2.0)

def torus_dists(P,Q,same):
    d=np.abs(P[:,None,:]-Q[None,:,:]); d=np.minimum(d,L-d)
    dist=np.hypot(d[...,0],d[...,1])
    if same:
        iu=np.triu_indices(len(P),k=1); return dist[iu],2
    return dist.ravel(),1

def K_and_g(dists,mult,na,nbp):
    K=np.array([(dists<=r).sum()*mult for r in r_grid])*A/(na*nbp)
    g=np.zeros_like(r_grid)
    for k,r in enumerate(r_grid):
        u=(r-dists)/h; m=np.abs(u)<1
        g[k]=(0.75/h*(1-u[m]**2)).sum()*mult
    g*=A/(2*np.pi*r_grid*na*nbp)
    return K,g

Kpp=[];Kpm=[];Kmm=[];gpp=[];gpm=[];gmm=[]
for fp in files:
    data=np.loadtxt(fp,skiprows=13)
    P=data[data[:,0]==1][:,1:3]; M=data[data[:,0]==-1][:,1:3]
    npl,nmn=len(P),len(M)
    d,m=torus_dists(P,P,True);  K,g=K_and_g(d,m,npl,npl-1); Kpp.append(K); gpp.append(g)
    d,m=torus_dists(P,M,False); K,g=K_and_g(d,m,npl,nmn);   Kpm.append(K); gpm.append(g)
    d,m=torus_dists(M,M,True);  K,g=K_and_g(d,m,nmn,nmn-1); Kmm.append(K); gmm.append(g)
Kpp,Kpm,Kmm=(np.mean(np.array(v),axis=0) for v in (Kpp,Kpm,Kmm))
gpp,gpm,gmm=(np.mean(np.array(v),axis=0) for v in (gpp,gpm,gmm))
Kpois=np.pi*r_grid**2

# Fig 1 : configuration (meme style que le trace deja dans le rapport)
data=np.loadtxt(files[0],skiprows=13); p=data[:,0]==1
plt.figure(figsize=(6.4,6.2))
plt.scatter(data[p,1],data[p,2],marker='^',color='red',s=30,label='Positive (1)')
plt.scatter(data[~p,1],data[~p,2],marker='v',color='blue',s=30,label='Negative (-1)')
plt.title('Dislocation arrangement (fichier 1)')
plt.xlabel('X (nm)'); plt.ylabel('Y (nm)')
plt.legend(); plt.grid(True, linestyle='--', alpha=0.6); plt.axis('equal')
plt.xlim(0,L); plt.ylim(0,L)
plt.tight_layout(); plt.savefig('f1_pattern.png',dpi=150); plt.close()

# Fig 2 : K de Ripley (ecart a Poisson)
plt.figure(figsize=(8,5))
plt.plot(r_grid,Kpp-Kpois,'-',color='red',label='K++ - pi r^2')
plt.plot(r_grid,Kmm-Kpois,'--',color='blue',label='K-- - pi r^2')
plt.plot(r_grid,Kpm-Kpois,'-',color='black',linewidth=2,label='K+- - pi r^2')
plt.axvline(100,color='gray',linestyle=':')
plt.axhline(0,color='gray',linewidth=0.8)
plt.xlabel('r (nm)'); plt.ylabel('K(r) - pi r^2  (nm^2)')
plt.title('Ripley K functions (moyenne 100 fichiers)')
plt.legend(); plt.grid(True, alpha=0.4)
plt.tight_layout(); plt.savefig('f2_K.png',dpi=150); plt.close()

# Fig 3 : g(r)
plt.figure(figsize=(8,5))
plt.plot(r_grid,gpp,'-',color='red',label='g++')
plt.plot(r_grid,gmm,'--',color='blue',label='g--')
plt.plot(r_grid,gpm,'-',color='black',linewidth=2,label='g+-')
plt.axhline(1,color='gray',linewidth=0.8)
plt.axvline(100,color='gray',linestyle=':')
plt.xlabel('r (nm)'); plt.ylabel('g(r)')
plt.title('Pair correlation functions (moyenne 100 fichiers, h = 8 nm)')
plt.legend(); plt.grid(True, alpha=0.4)
plt.tight_layout(); plt.savefig('f3_g.png',dpi=150); plt.close()

# Fig 4 : combinaison signee
plt.figure(figsize=(8,4.4))
plt.plot(r_grid,0.5*(gpp+gmm)-gpm,'-',color='green')
plt.axhline(0,color='gray',linewidth=0.8)
plt.axvline(100,color='gray',linestyle=':')
plt.xlabel('r (nm)'); plt.ylabel('1/2 (g++ + g--) - g+-')
plt.title('Correlation signee')
plt.grid(True, alpha=0.4)
plt.tight_layout(); plt.savefig('f4_signee.png',dpi=150); plt.close()

# Fig 5 : convergence des energies (simple, sans annotations)
plt.figure(figsize=(7,4.4))
noms=['PBC2','Aoufi\n(ancien code)','Aoufi\n(corrige)']
vals=[1.31e5,9.34e5,1.305e5]
plt.bar(noms,vals,color=['tab:blue','tab:red','tab:green'],width=0.55)
for i,v in enumerate(vals):
    plt.text(i,v*1.02,f'{v:.2e}',ha='center')
plt.ylabel('Energie stockee (J/m^3)')
plt.title('Comparaison des energies')
plt.grid(True,axis='y',alpha=0.4)
plt.tight_layout(); plt.savefig('f5_energies.png',dpi=150); plt.close()
print("figures sobres ok")
