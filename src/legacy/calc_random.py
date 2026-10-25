# Calcul E_s pour les 4 modeles de dislocations aleatoires (sans dipoles)
# Methodes : formules analytiques Aoufi (corrigees) + PBC1 (images 3x3)
# Usage : python calc_random.py <dossier> <tag>
import numpy as np, glob, os, sys

DOSSIER = sys.argv[1] if len(sys.argv)>1 else '.'
TAG     = sys.argv[2] if len(sys.argv)>2 else 'out'
OUT     = f'es_rand_{TAG}'
os.makedirs(OUT, exist_ok=True)

mu=2.6e10; pi=np.pi; N=50000; L=1000.0; A=L*L

def parse(fp):
    with open(fp) as f: lines=f.readlines()
    z_uvw = np.array([float(x) for x in lines[2].split('#')[0].split()])
    b_uvw = np.array([float(x) for x in lines[4].split('#')[0].split()])
    a_cell= float(lines[7].split('#')[0])
    side  = float(lines[8].split('#')[0])
    nu    = float(lines[10].split('#')[0])
    n     = int(float(lines[11].split('#')[0]))
    arr   = np.array([[float(v) for v in lines[i].split()] for i in range(13,13+n)])
    l_uni = z_uvw/np.linalg.norm(z_uvw)
    b_vec = b_uvw*(a_cell/2.0)
    b     = np.linalg.norm(b_vec)
    bs    = float(np.dot(l_uni,b_vec))
    be    = float(np.sqrt(max(b**2-bs**2,0)))
    return arr[:,0],arr[:,1],arr[:,2],nu,side,a_cell,b,be,bs

def wall_eps(D,x,y,xD,yD,mu,nu,be):
    X=(x-xD)/D; Y=(y-yD)/D
    ch=np.cosh(2*pi*X); c=np.cos(2*pi*Y)
    sh=np.sinh(2*pi*X); sn=np.sin(2*pi*Y)
    den=ch-c
    s11=-mu*be/(2*(1-nu)*D)*sn*(den+2*pi*X*sh)/den**2
    s22=(mu*be/(2*pi*(1-nu)*D))*(-pi*sn/den+2*X*pi**2*sh*sn/den**2)
    s12=(mu*be/(2*pi*(1-nu)*D))*2*pi**2*X*(ch*c-1)/den**2
    return ((1-nu)*s11-nu*s22)/(2*mu),((1-nu)*s22-nu*s11)/(2*mu),s12/(2*mu)

def screw_eps(x,y,xD,yD,mu,nu,bs):
    dx=x-xD; dy=y-yD; r2=dx*dx+dy*dy
    C=bs/(4*pi)
    e13=-C*dy/r2; e23=C*dx/r2
    return e13,e23

def energy_edge(e11,e22,e12,mu,nu):
    E=2*mu*(1+nu); nup=nu/(1-2*nu)
    s11=E/(1+nu)*(e11+nup*(e11+e22))
    s22=E/(1+nu)*(e22+nup*(e11+e22))
    return 0.5*(s11*e11+s22*e22+2*E/(1+nu)*e12*e12)

def energy_screw(e13,e23,mu):
    s13=2*mu*e13; s23=2*mu*e23
    return 0.5*(s13*e13+s23*e23)

def torus_mask(x,y,xd,yd,L,r0):
    mask=np.ones(len(x),bool)
    for k in range(len(xd)):
        dx=np.abs(x-xd[k]); dx=np.minimum(dx,L-dx)
        dy=np.abs(y-yd[k]); dy=np.minimum(dy,L-dy)
        mask&=(dx*dx+dy*dy)>=r0*r0
    return mask

files=sorted(glob.glob(os.path.join(DOSSIER,'*.dat')))
todo=[f for f in files
      if not os.path.exists(os.path.join(OUT,os.path.basename(f)+'.npz'))]
print(f"[{TAG}] {len(todo)} fichiers a traiter")

for fp in todo:
    sgn,xd,yd,nu,side,a_cell,b,be,bs=parse(fp)
    r0=2.7*b; D=side
    idx=int(''.join(filter(str.isdigit,os.path.basename(fp).split('_')[-1]))or'1')
    rng=np.random.default_rng(2000+idx)
    x=rng.uniform(0,L,N); y=rng.uniform(0,L,N)
    mask=torus_mask(x,y,xd,yd,L,r0)
    is_screw=(be<1e-6)
    CH=64

    # --- Formules analytiques (mur en y, x=-1,0,+1) ---
    if is_screw:
        E13=np.zeros(N); E23=np.zeros(N)
        for n_ in (-1,0,1):
            for c0 in range(0,len(sgn),CH):
                sl=slice(c0,c0+CH)
                e13,e23=screw_eps(x[None,:],y[None,:],(xd[sl]+n_*D)[:,None],yd[sl][:,None],mu,nu,bs)
                s=sgn[sl][:,None]
                E13+=(s*e13).sum(0); E23+=(s*e23).sum(0)
        w_ana=np.where(mask,energy_screw(E13,E23,mu),0.)
    else:
        E11=np.zeros(N); E22=np.zeros(N); E12=np.zeros(N)
        for n_ in (-1,0,1):
            for c0 in range(0,len(sgn),CH):
                sl=slice(c0,c0+CH)
                e1,e2,e3=wall_eps(D,x[None,:],y[None,:],(xd[sl]+n_*D)[:,None],yd[sl][:,None],mu,nu,be)
                s=sgn[sl][:,None]
                E11+=(s*e1).sum(0); E22+=(s*e2).sum(0); E12+=(s*e3).sum(0)
        w_ana=np.where(mask,energy_edge(E11,E22,E12,mu,nu),0.)
    Es_ana=w_ana.mean()

    # --- PBC1 (images 3x3) ---
    if is_screw:
        E13=np.zeros(N); E23=np.zeros(N)
        for n_ in (-1,0,1):
            for m_ in (-1,0,1):
                for c0 in range(0,len(sgn),CH):
                    sl=slice(c0,c0+CH)
                    e13,e23=screw_eps(x[None,:],y[None,:],(xd[sl]+n_*D)[:,None],(yd[sl]+m_*D)[:,None],mu,nu,bs)
                    s=sgn[sl][:,None]
                    E13+=(s*e13).sum(0); E23+=(s*e23).sum(0)
        w_pbc=np.where(mask,energy_screw(E13,E23,mu),0.)
    else:
        E11=np.zeros(N); E22=np.zeros(N); E12=np.zeros(N)
        C_=be/(4*pi*(1-nu))
        for n_ in (-1,0,1):
            for m_ in (-1,0,1):
                for c0 in range(0,len(sgn),CH):
                    sl=slice(c0,c0+CH)
                    xD=(xd[sl]+n_*D)[:,None]; yD=(yd[sl]+m_*D)[:,None]
                    dx=xD-x[None,:]; dy=yD-y[None,:]
                    r2=dx*dx+dy*dy; df=dx*dx-dy*dy
                    s=sgn[sl][:,None]
                    E11+=(-s*C_*dy*(2*dx*dx+(1-2*nu)*r2)/r2**2).sum(0)
                    E22+=(s*C_*dy*(df+2*nu*r2)/r2**2).sum(0)
                    E12+=(s*C_*dx*df/r2**2).sum(0)
        w_pbc=np.where(mask,energy_edge(E11,E22,E12,mu,nu),0.)
    Es_pbc=w_pbc.mean()

    np.savez(os.path.join(OUT,os.path.basename(fp)+'.npz'),
             Es_ana=Es_ana,Es_pbc=Es_pbc,b=b,be=be,bs=bs,r0=r0,is_screw=is_screw)
    print(f"  {os.path.basename(fp)[-28:]}  Ana={Es_ana:.4e}  PBC1={Es_pbc:.4e}")
print(f"[{TAG}] termine")
