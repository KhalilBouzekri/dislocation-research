"""
Calcule pour chaque fichier :
  - E_s (formules analytiques, r0=2.7b)
  - g++, g+-, g--, Ga (antisymmetrique), Gs (symetrique)
  Ga et Gs sont les fonctions de Gaal & Geszti (1969) eq. 6 et 7,
  exprimees en termes de g :
    Ga(r) = rho * [ g++(r) - g+-(r) ]   (proportionnel a G^a)
    Gs(r) = rho * [ g++(r) + g+-(r) ]   (proportionnel a G^s)
  (le prefacteur rho/2 est absorbed dans la normalisation de g)
  On sort : E_s, g++, g+-, g--, Ga, Gs moyennes sur 100 fichiers.
"""
import numpy as np, glob, os, sys

DOSSIER = sys.argv[1] if len(sys.argv)>1 else '/tmp/resu'
TAG     = sys.argv[2] if len(sys.argv)>2 else 'fixe'
OUT     = f'/tmp/es_out_{TAG}'
os.makedirs(OUT, exist_ok=True)

mu=2.6e10; pi=np.pi
N=50000; h=8.0; r_grid=np.arange(2.0,402.0,2.0); L=1600.0; A_box=L*L

def parse(fp):
    with open(fp) as f: lines=f.readlines()
    a_cell=float(lines[7].split('#')[0]); side=float(lines[8].split('#')[0])
    nu=float(lines[10].split('#')[0]); n=int(float(lines[11].split('#')[0]))
    arr=np.array([[float(v) for v in lines[i].split()] for i in range(13,13+n)])
    return arr[:,0],arr[:,1],arr[:,2],nu,side,a_cell

def wall_eps(D,x,y,xD,yD,mu,nu,be):
    X=(x-xD)/D; Y=(y-yD)/D
    ch=np.cosh(2*pi*X); c=np.cos(2*pi*Y); sh=np.sinh(2*pi*X); sn=np.sin(2*pi*Y)
    den=ch-c
    s11=-mu*be/(2*(1-nu)*D)*sn*(den+2*pi*X*sh)/den**2
    s22=(mu*be/(2*pi*(1-nu)*D))*(-pi*sn/den+2*X*pi**2*sh*sn/den**2)
    s12=(mu*be/(2*pi*(1-nu)*D))*2*pi**2*X*(ch*c-1)/den**2
    return ((1-nu)*s11-nu*s22)/(2*mu),((1-nu)*s22-nu*s11)/(2*mu),s12/(2*mu)

def energy_density(e11,e22,e12,mu,nu):
    E=2*mu*(1+nu); nup=nu/(1-2*nu)
    s11=E/(1+nu)*(e11+nup*(e11+e22)); s22=E/(1+nu)*(e22+nup*(e11+e22))
    return 0.5*(s11*e11+s22*e22+2*E/(1+nu)*e12*e12)

def torus_dists(P,Q,same):
    d=np.abs(P[:,None,:]-Q[None,:,:]); d=np.minimum(d,L-d)
    dist=np.hypot(d[...,0],d[...,1])
    if same:
        iu=np.triu_indices(len(P),k=1); return dist[iu],2
    return dist.ravel(),1

def compute_g(dists,mult,na,nbp):
    g=np.zeros_like(r_grid)
    for k,r in enumerate(r_grid):
        u=(r-dists)/h; m=np.abs(u)<1
        g[k]=(0.75/h*(1-u[m]**2)).sum()*mult
    g*=A_box/(2*pi*r_grid*na*nbp)
    return g

files=sorted(glob.glob(os.path.join(DOSSIER,'*.dat')))
todo=[f for f in files if not os.path.exists(os.path.join(OUT,os.path.basename(f)+'.npz'))]
print(f"[{TAG}] {len(todo)} fichiers a traiter sur {len(files)}")

for fp in todo:
    sgn,xd,yd,nu,side,a_cell=parse(fp)
    b=a_cell/np.sqrt(2); be=b; r0=2.7*b; D=side
    idx=int(os.path.basename(fp).split('_')[-1].split('.')[0])
    rng=np.random.default_rng(1000+idx)
    x=rng.uniform(0,L,N); y=rng.uniform(0,L,N)

    # masque coupure (distance torique)
    mask=np.ones(N,bool)
    for k in range(len(sgn)):
        dx=np.abs(x-xd[k]); dx=np.minimum(dx,L-dx)
        dy=np.abs(y-yd[k]); dy=np.minimum(dy,L-dy)
        mask&=(dx*dx+dy*dy)>=r0*r0

    # --- E_s analytique (mur en y, x=-D,0,+D) ---
    E11=np.zeros(N); E22=np.zeros(N); E12=np.zeros(N)
    CH=64
    for n_ in (-1,0,1):
        for c0 in range(0,len(sgn),CH):
            sl=slice(c0,c0+CH)
            e1,e2,e3=wall_eps(D,x[None,:],y[None,:],(xd[sl]+n_*D)[:,None],yd[sl][:,None],mu,nu,be)
            s=sgn[sl][:,None]
            E11+=(s*e1).sum(0); E22+=(s*e2).sum(0); E12+=(s*e3).sum(0)
    w=np.where(mask,energy_density(E11,E22,E12,mu,nu),0.0)
    Es=w.mean()

    # --- g++, g+-, g-- ---
    P=np.column_stack([xd[sgn==1],yd[sgn==1]])
    M=np.column_stack([xd[sgn==-1],yd[sgn==-1]])
    npl,nmn=len(P),len(M)
    d,mult=torus_dists(P,P,True);  gpp=compute_g(d,mult,npl,npl-1)
    d,mult=torus_dists(P,M,False); gpm=compute_g(d,mult,npl,nmn)
    d,mult=torus_dists(M,M,True);  gmm=compute_g(d,mult,nmn,nmn-1)

    # Ga et Gs (Gaal & Geszti eq 6 et 7, version normalisee par rho)
    Ga=gpp-gpm   # proportionnel a G^a (negatif = energie reduite)
    Gs=gpp+gpm   # proportionnel a G^s (geometrique, signe-insensible)

    np.savez(os.path.join(OUT,os.path.basename(fp)+'.npz'),
             Es=Es,gpp=gpp,gpm=gpm,gmm=gmm,Ga=Ga,Gs=Gs,r=r_grid)
    print(f"  {os.path.basename(fp)}  Es={Es:.4e}  g+-_max={gpm.max():.2f}")

print(f"[{TAG}] termine")
