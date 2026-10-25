# Calcul de l'energie stockee E_s pour chaque fichier, selon 4 traitements :
#   PBC_0 : dislocations de la boite seule (aucune image)
#   PBC_1 : images n,m in [-1,1]  (3x3)
#   PBC_2 : images n,m in [-2,2]  (5x5)
#   ANA   : formules analytiques corrigees (mur infini en y), repetitions x in {-1,0,1}
#           + variantes x in {0} et x in [-2,2] pour l'etude de convergence
# Rayon de coupure interieur r0 = 2.7*b ; les points a distance (torique) < r0
# d'une dislocation ont w = 0. Les 4 traitements utilisent les MEMES points MC.
# Script reprenable : traite au plus MAXF fichiers non encore faits puis s'arrete.
import numpy as np, glob, os, sys
os.makedirs('es_out', exist_ok=True)

MAXF = int(sys.argv[1]) if len(sys.argv) > 1 else 10
N    = 50000
OUT  = 'es_out'
mu, nuP = 2.6e10, None   # nu lu dans chaque fichier
pi = np.pi

def parse(fp):
    with open(fp) as f: lines = f.readlines()
    a_cell = float(lines[7].split('#')[0]); side = float(lines[8].split('#')[0])
    nu = float(lines[10].split('#')[0]); n = int(float(lines[11].split('#')[0]))
    arr = np.array([[float(v) for v in lines[i].split()] for i in range(13, 13+n)])
    return arr[:,0], arr[:,1], arr[:,2], nu, side, a_cell

def wall_eps(D, x, y, xD, yD, mu, nu, be):
    """Epsilons du mur (formules corrigees, via Hooke depuis les sigma exacts)."""
    X = (x-xD)/D; Y = (y-yD)/D
    ch = np.cosh(2*pi*X); c = np.cos(2*pi*Y)
    sh = np.sinh(2*pi*X); sn = np.sin(2*pi*Y)
    den = ch - c
    s11 = -mu*be/(2*(1-nu)*D) * sn*(den + 2*pi*X*sh)/den**2
    s22 = (mu*be/(2*pi*(1-nu)*D)) * (-pi*sn/den + 2*X*pi**2*sh*sn/den**2)
    s12 = (mu*be/(2*pi*(1-nu)*D)) * 2*pi**2*X*(ch*c-1)/den**2
    return ((1-nu)*s11-nu*s22)/(2*mu), ((1-nu)*s22-nu*s11)/(2*mu), s12/(2*mu)

def energy(e11, e22, e12, mu, nu):
    E = 2*mu*(1+nu); nup = nu/(1-2*nu)
    s11 = E/(1+nu)*(e11+nup*(e11+e22)); s22 = E/(1+nu)*(e22+nup*(e11+e22))
    s12 = E/(1+nu)*e12
    return 0.5*(s11*e11 + s22*e22 + 2*s12*e12)

files = sorted(glob.glob('*.dat'))
todo = [f for f in files if not os.path.exists(
        os.path.join(OUT, os.path.basename(f)+'.npz'))][:MAXF]
print(f"{len(todo)} fichier(s) a traiter dans ce lot")

for fp in todo:
    sgn, xd, yd, nu, L, a_cell = parse(fp)
    b = a_cell/np.sqrt(2); be = b; r0 = 2.7*b; D = L
    idx = int(os.path.basename(fp).split('_')[-1].split('.')[0])
    rng = np.random.default_rng(1000+idx)          # reproductible, propre au fichier
    x = rng.uniform(0, L, N); y = rng.uniform(0, L, N)

    # ---- masque commun : distance torique a la dislocation la plus proche ----
    mask = np.ones(N, bool)
    for k in range(len(sgn)):
        dx = np.abs(x-xd[k]); dx = np.minimum(dx, L-dx)
        dy = np.abs(y-yd[k]); dy = np.minimum(dy, L-dy)
        mask &= (dx*dx+dy*dy) >= r0*r0

    # ---- PBC_0/1/2 : champs classiques, accumulation anneau par anneau -----
    C = be/(4*pi*(1-nu))
    x32 = x.astype(np.float32); y32 = y.astype(np.float32)
    Cs  = (sgn*C).astype(np.float32)
    E11 = np.zeros(N, np.float64); E22 = np.zeros(N, np.float64); E12 = np.zeros(N, np.float64)
    w_rings = {}
    offsets_by_ring = {0: [(0,0)],
                       1: [(n_,m_) for n_ in (-1,0,1) for m_ in (-1,0,1) if (n_,m_)!=(0,0)],
                       2: [(n_,m_) for n_ in range(-2,3) for m_ in range(-2,3)
                           if max(abs(n_),abs(m_))==2]}
    CH = 64
    for ring in (0,1,2):
        for (n_,m_) in offsets_by_ring[ring]:
            ox = np.float32(n_*D); oy = np.float32(m_*D)
            for c0 in range(0, len(sgn), CH):
                sl = slice(c0, c0+CH)
                dx = (xd[sl].astype(np.float32)[:,None]+ox) - x32[None,:]
                dy = (yd[sl].astype(np.float32)[:,None]+oy) - y32[None,:]
                dx2 = dx*dx; dy2 = dy*dy
                r2 = dx2+dy2; df = dx2-dy2
                inv2 = 1.0/(r2*r2)
                cs = Cs[sl][:,None]
                E11 += (cs*(-dy)*(2*dx2+(1-2*nu)*r2)*inv2).sum(0)
                E22 += (cs*  dy *(df+2*nu*r2)      *inv2).sum(0)
                E12 += (cs*  dx *df                *inv2).sum(0)
        w = np.where(mask, energy(E11, E22, E12, mu, nu), 0.0)
        w_rings[ring] = w.mean()

    # ---- formules analytiques (mur y) : x-repetitions 0 / 1 / 2 ------------
    A11 = np.zeros(N); A22 = np.zeros(N); A12 = np.zeros(N)
    w_ana = {}
    for rep, ns in ((0,[0]), (1,[-1,1]), (2,[-2,2])):
        for n_ in ns:
            for c0 in range(0, len(sgn), CH):
                sl = slice(c0, c0+CH)
                e1, e2, e3 = wall_eps(D, x[None,:], y[None,:],
                                      (xd[sl]+n_*D)[:,None], yd[sl][:,None], mu, nu, be)
                s = sgn[sl][:,None]
                A11 += (s*e1).sum(0); A22 += (s*e2).sum(0); A12 += (s*e3).sum(0)
        w = np.where(mask, energy(A11, A22, A12, mu, nu), 0.0)
        w_ana[rep] = w.mean()

    np.savez(os.path.join(OUT, os.path.basename(fp)+'.npz'),
             E0=w_rings[0], E1=w_rings[1], E2=w_rings[2],
             A0=w_ana[0], A1=w_ana[1], A2=w_ana[2], b=b, r0=r0)
    print(f"  {os.path.basename(fp)}  PBC0={w_rings[0]:.4e}  PBC1={w_rings[1]:.4e}  "
          f"PBC2={w_rings[2]:.4e}  ANA(x±1)={w_ana[1]:.4e}")
print("lot termine")
