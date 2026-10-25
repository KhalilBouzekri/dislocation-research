"""
Fonctions K de Ripley et de correlation de paires g(r) pour les dislocations,
adaptees aux 3 types de paires : (+,+), (+,-) [= (-,+)], (-,-).
References : Illian, Penttinen, Stoyan & Stoyan (2008),
  K : eq. (4.3.1) p.215 ; g : eqs. (4.3.7)/(4.3.10) p.219.
Correction de bord : distance sur le tore (image minimale), naturelle ici
car le systeme physique est periodique (PBC).
Estimateurs :
  K_ab(r) = A/(n_a*n_b') * somme des paires a-b avec d_tore <= r
            (n_b' = n_b-1 si a==b, sinon n_b)
  g_ab(r) = A/(2*pi*r*n_a*n_b') * somme k_h(r - d_ij)   (noyau d'Epanechnikov)
"""
import numpy as np, glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

L = 1600.0; A = L*L
files = sorted(glob.glob('/tmp/resu/*.dat'))
h = 8.0                                   # largeur de bande du noyau [nm]
r_grid = np.arange(2.0, 402.0, 2.0)       # rayons d'evaluation [nm]

def torus_dists(P, Q, same):
    d = np.abs(P[:,None,:]-Q[None,:,:]); d = np.minimum(d, L-d)
    dist = np.hypot(d[...,0], d[...,1])
    if same:
        iu = np.triu_indices(len(P), k=1)
        return dist[iu], 2                 # chaque paire compte 2 fois (i,j)+(j,i)
    return dist.ravel(), 1

def K_and_g(dists, mult, na, nbp):
    # K cumulatif
    K = np.array([(dists<=r).sum()*mult for r in r_grid]) * A/(na*nbp)
    # g par noyau d'Epanechnikov
    g = np.zeros_like(r_grid)
    for k,r in enumerate(r_grid):
        u = (r-dists)/h; m = np.abs(u)<1
        g[k] = (0.75/h*(1-u[m]**2)).sum()*mult
    g *= A/(2*np.pi*r_grid*na*nbp)
    return K, g

Kpp=[];Kpm=[];Kmm=[];gpp=[];gpm=[];gmm=[]
for fp in files:
    data = np.loadtxt(fp, skiprows=13)
    P = data[data[:,0]== 1][:,1:3]         # points +
    M = data[data[:,0]==-1][:,1:3]         # points -
    npl, nmn = len(P), len(M)
    d,mult = torus_dists(P,P,True);  K,g = K_and_g(d,mult,npl,npl-1); Kpp.append(K); gpp.append(g)
    d,mult = torus_dists(P,M,False); K,g = K_and_g(d,mult,npl,nmn);   Kpm.append(K); gpm.append(g)
    d,mult = torus_dists(M,M,True);  K,g = K_and_g(d,mult,nmn,nmn-1); Kmm.append(K); gmm.append(g)

Kpp,Kpm,Kmm = (np.mean(np.array(v),axis=0) for v in (Kpp,Kpm,Kmm))
gpp,gpm,gmm = (np.mean(np.array(v),axis=0) for v in (gpp,gpm,gmm))
Kpois = np.pi*r_grid**2

np.savez('/tmp/ripley_results.npz', r=r_grid, Kpp=Kpp,Kpm=Kpm,Kmm=Kmm,
         gpp=gpp,gpm=gpm,gmm=gmm)

i100 = np.argmin(np.abs(r_grid-100))
print(f"Moyennes sur {len(files)} fichiers, correction de bord = tore, h = {h} nm")
print(f"g(+-) au pic (r={r_grid[np.argmax(gpm)]:.0f} nm) = {gpm.max():.2f}   (Poisson: 1)")
print(f"g(++) a r=100 nm = {gpp[i100]:.3f} ; g(--) = {gmm[i100]:.3f}")
print(f"Saut de K(+-) attendu a r=100 : A/n- = {A/128:.0f} nm^2 ;",
      f"mesure : {Kpm[i100+3]-Kpm[i100-3]:.0f} nm^2 (sur ~12 nm)")

# ---------------- FIGURES ----------------
plt.rcParams.update({'font.size':11})
# Fig 1 : exemple de configuration
data = np.loadtxt(files[0], skiprows=13)
fig,ax=plt.subplots(figsize=(6.6,6.2))
p=data[:,0]==1
ax.scatter(data[p,1],data[p,2],marker='^',c='crimson',s=26,label='sens +1')
ax.scatter(data[~p,1],data[~p,2],marker='v',c='royalblue',s=26,label='sens -1')
ax.set(xlabel='x [nm]',ylabel='y [nm]',title='Configuration n°1 : 128 dipôles (longueur 100 nm)',
       xlim=(0,L),ylim=(0,L),aspect='equal')
ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig('/tmp/fig_pattern.png',dpi=160); plt.close()

# Fig 2 : fonctions K (ecart a Poisson)
fig,ax=plt.subplots(figsize=(7.6,5.2))
ax.plot(r_grid,Kpp-Kpois,'-',c='crimson',lw=2,label='$K_{++}(r)-\\pi r^2$')
ax.plot(r_grid,Kmm-Kpois,'--',c='royalblue',lw=2,label='$K_{--}(r)-\\pi r^2$')
ax.plot(r_grid,Kpm-Kpois,'-',c='black',lw=2.4,label='$K_{+-}(r)-\\pi r^2$')
ax.axhline(0,c='gray',lw=1); ax.axvline(100,c='gray',ls=':',lw=1.4)
ax.annotate('longueur de dipôle\n(100 nm)',xy=(100,ax.get_ylim()[1]*0. + (Kpm-Kpois).max()*0.55),
            xytext=(150,(Kpm-Kpois).max()*0.75),arrowprops=dict(arrowstyle='->'))
ax.set(xlabel='r [nm]',ylabel='$K(r)-\\pi r^2$  [nm$^2$]',
       title='Fonctions K de Ripley par type de paire (moyenne 100 fichiers, tore)')
ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig('/tmp/fig_K.png',dpi=160); plt.close()

# Fig 3 : fonctions g
fig,ax=plt.subplots(figsize=(7.6,5.2))
ax.plot(r_grid,gpp,'-',c='crimson',lw=2,label='$g_{++}(r)$')
ax.plot(r_grid,gmm,'--',c='royalblue',lw=2,label='$g_{--}(r)$')
ax.plot(r_grid,gpm,'-',c='black',lw=2.4,label='$g_{+-}(r)$')
ax.axhline(1,c='gray',lw=1.2,label='Poisson : $g=1$')
ax.axvline(100,c='gray',ls=':',lw=1.4)
ax.set(xlabel='r [nm]',ylabel='g(r)',
       title='Fonctions de corrélation de paires (moyenne 100 fichiers, noyau h=8 nm)')
ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig('/tmp/fig_g.png',dpi=160); plt.close()

# Fig 4 : zoom log sur g+- et combinaison "signee"
fig,axs=plt.subplots(1,2,figsize=(11,4.6))
axs[0].semilogy(r_grid,gpm,'-',c='black',lw=2)
axs[0].axhline(1,c='gray',lw=1); axs[0].axvline(100,c='gray',ls=':')
axs[0].set(xlabel='r [nm]',ylabel='$g_{+-}(r)$ (log)',title='Pic de corrélation croisée à r = 100 nm')
axs[0].grid(alpha=.3,which='both')
gs = 0.5*(gpp+gmm)-gpm
axs[1].plot(r_grid,gs,'-',c='darkgreen',lw=2)
axs[1].axhline(0,c='gray',lw=1); axs[1].axvline(100,c='gray',ls=':')
axs[1].set(xlabel='r [nm]',ylabel='$\\frac{1}{2}[g_{++}+g_{--}]-g_{+-}$',
           title='Corrélation "signée" (écrantage des dipôles)')
axs[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig('/tmp/fig_zoom.png',dpi=160); plt.close()
print("4 figures generees.")
