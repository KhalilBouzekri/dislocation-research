"""
AUDIT DU FACTEUR ~7 ENTRE L'ENERGIE "AOUFI" ET L'ENERGIE PBC2
=============================================================
Ce script prouve numeriquement que le facteur ~7 provient d'erreurs de
transcription des formules epsilon_11 et epsilon_22 dans le code
(Dislocations__1_.py), et non de l'hypothese physique des murs infinis.

Methode :
  1. VERITE TERRAIN : le champ d'un "mur infini" de dislocations est calcule
     par sommation brute de 400 001 images des formules classiques d'une
     dislocation coin isolee (formules standard, memes que la route PBC2).
  2. Chaque fonction analytique (code et document) est comparee a ce mur exact.
  3. L'energie stockee est calculee sur les vrais fichiers .dat par 3 routes :
     PBC2 / Aoufi-tel-que-code / Aoufi-corrige.

Resultat (3 fichiers, 40 000 points MC) :
     PBC2                  = 1.31e5 J/m^3
     Aoufi tel que code    = 9.34e5 J/m^3   -> facteur 7.16  (= le "x7" du rapport)
     Aoufi corrige         = 1.31e5 J/m^3   -> facteur 1.000 (identique a PBC2 !)

Diagnostic detaille :
  - sigma22, sigma12, epsilon12 (code)  : EXACTS   (ratio 1.0000 vs mur exact)
  - sigma11 (code = document)           : trop petit d'un facteur pi exactement
      -> coquille dans le DOCUMENT : le prefacteur doit etre mu*be/(2(1-nu)D)
         et non mu*be/(2*pi*(1-nu)D). Sans effet sur l'energie (les sigma ne
         sont pas utilises dans la route energie), mais a corriger.
  - epsilon11 (code) : 2 erreurs de transcription par rapport au document
      (a) ligne 295 : `be*(-pi*sin)/(ch-c) - 2*X*pi**2*(...)` --> par priorite
          des operateurs, `be` ne multiplie QUE le 1er terme ; le 2e terme
          (sinh*sin) n'a pas de be => il est 1/be = 3.5x trop grand
          (et dimensionnellement faux).
      (b) ligne 297 : `(be*nu/...)*(2*nu*pi*sin)` => 2*nu^2*be au lieu de
          2*nu*be (un facteur nu de trop).
      NB : la formule epsilon11 DU DOCUMENT est, elle, EXACTE (ratio 1.0000).
  - epsilon22 (code) : meme `be` manquant sur le terme sinh*sin + signes des
      2 premiers termes inverses par rapport au document.
      ATTENTION : la formule epsilon22 TELLE QU'IMPRIMEE DANS LE DOCUMENT est
      elle-meme incorrecte (sa limite "une dislocation" ne redonne pas le
      epsilon_yy classique). A clarifier avec M. Aoufi (original de la note).

Consequence : la conclusion du rapport ("les equations d'Aoufi surestiment
l'energie a cause de l'hypothese des murs infinis") est a reviser : une fois
les epsilon corriges, la methode Aoufi donne LA MEME energie que PBC2, en
plus rapide (periodicite en y exacte, 3 images en x suffisent contre 25).
"""
import numpy as np
import glob

pi = np.pi

# =====================================================================
# 1) FORMULES CLASSIQUES D'UNE DISLOCATION COIN ISOLEE (verite de base)
#    (identiques a la route PBC2 du code ; verifiees vs Hull & Bacon)
# =====================================================================
def eps_single(x, y, nu, be):
    C = be/(4*pi*(1-nu)); r2 = x*x+y*y; r4 = r2*r2
    e11 = -C*(y/r4)*(2*x*x+(1-2*nu)*r2)
    e22 =  C*(y/r4)*((x*x-y*y)+2*nu*r2)
    e12 =  C*(x*(x*x-y*y)/r4)
    return e11, e22, e12

def wall_numeric(x, y, xD, yD, D, nu, be, M=200000):
    """Mur EXACT : dislocation repetee en (xD, yD+m*D), m=-M..M (somme brute)."""
    m = np.arange(-M, M+1)
    dx = x-xD; dy = y-(yD+m*D)
    e11, e22, e12 = eps_single(dx, dy, nu, be)
    return e11.sum(), e22.sum(), e12.sum()

# =====================================================================
# 2) FONCTIONS TELLES QUE CODEES PAR L'ELEVE (recopiees a l'identique)
# =====================================================================
def e11_code(D,x,y,xD,yD,nu,be):
    X=(x-xD)/D; Y=(y-yD)/D
    s=be*(-pi*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y)) \
       -2*X*pi**2*(np.sinh(2*pi*X)*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y))**2
    s/=4*pi*(1-nu)*D
    s+=(be*nu/(4*pi*(1-nu)*D))*(2*nu*pi*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    return s

def e22_code(D,x,y,xD,yD,nu,be):
    X=(x-xD)/D; Y=(y-yD)/D
    s=be*(-pi*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y)) \
       +2*X*pi**2*(np.sinh(2*pi*X)*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y))**2
    s/=4*pi*(1-nu)*D
    s+=(-be*nu/(4*pi*(1-nu)*D))*(pi*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    return s

def e12_code(D,x,y,xD,yD,nu,be):
    X=(x-xD)/D; Y=(y-yD)/D
    s=2*pi**2*X*(np.cosh(2*pi*X)*np.cos(2*pi*Y)-1)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))**2
    return s*be/(4*pi*(1-nu)*D)

# =====================================================================
# 3) FONCTIONS CORRIGEES (mur analytique exact)
#    sigma11 : facteur pi retabli ; sigma22/sigma12 : inchanges (corrects)
#    epsilons : deduits des sigma par la loi de Hooke (deformation plane)
# =====================================================================
def eps_wall_fixed(D,x,y,xD,yD,mu,nu,be):
    X=(x-xD)/D; Y=(y-yD)/D
    ch=np.cosh(2*pi*X); c=np.cos(2*pi*Y)
    sh=np.sinh(2*pi*X); sn=np.sin(2*pi*Y)
    den=ch-c
    s11=-mu*be/(2*(1-nu)*D)*sn*(den+2*pi*X*sh)/den**2      # pi retire du denominateur
    s22=(mu*be/(2*pi*(1-nu)*D))*(-pi*sn/den+2*X*pi**2*sh*sn/den**2)
    s12=(mu*be/(2*pi*(1-nu)*D))*2*pi**2*X*(ch*c-1)/den**2
    e11=((1-nu)*s11-nu*s22)/(2*mu)
    e22=((1-nu)*s22-nu*s11)/(2*mu)
    e12=s12/(2*mu)
    return e11,e22,e12

# =====================================================================
# 4) ENERGIE (identique au code : Hooke deformation plane puis 1/2 sigma:eps)
# =====================================================================
def energy(e11,e22,e12,mu,nu):
    E=2*mu*(1+nu); nup=nu/(1-2*nu)
    s11=E/(1+nu)*(e11+nup*(e11+e22)); s22=E/(1+nu)*(e22+nup*(e11+e22))
    s12=E/(1+nu)*e12
    return 0.5*(s11*e11+s22*e22+2*s12*e12)

def parse(fp):
    with open(fp) as f: lines=f.readlines()
    a_cell=float(lines[7].split('#')[0]); side=float(lines[8].split('#')[0])
    nu=float(lines[10].split('#')[0]); n=int(float(lines[11].split('#')[0]))
    dis=[(int(v[0]),float(v[1]),float(v[2]))
         for v in (lines[i].split() for i in range(13,13+n))]
    return dis,nu,side,a_cell

# =====================================================================
# 5) TESTS
# =====================================================================
if __name__ == "__main__":
    mu=2.6e10; nu=0.345; a=0.40494; be=a/np.sqrt(2); D=1600.

    print("TEST A : fonctions du code vs MUR EXACT (ratio ; 1.0000 = correct)")
    for (x,y) in [(430.,270.),(900.,1200.),(150.,760.)]:
        t11,t22,t12 = wall_numeric(x,y,800.,800.,D,nu,be)
        f11,f22,f12 = eps_wall_fixed(D,x,y,800.,800.,mu,nu,be)
        print(f"  pt({x:5.0f},{y:5.0f})  "
              f"e11_code:{e11_code(D,x,y,800.,800.,nu,be)/t11:7.3f}  "
              f"e22_code:{e22_code(D,x,y,800.,800.,nu,be)/t22:7.3f}  "
              f"e12_code:{e12_code(D,x,y,800.,800.,nu,be)/t12:7.3f}  |  "
              f"corriges: {f11/t11:6.4f} {f22/t22:6.4f} {f12/t12:6.4f}")

    print("\nTEST B : energie sur fichiers reels (3 fichiers, 40 000 pts MC)")
    files=sorted(glob.glob('*.dat'))[:3] or sorted(glob.glob('/tmp/resu/*.dat'))[:3]
    rng=np.random.default_rng(42); N=40000
    Rp=[];Rc_=[];Rf=[]
    for fp in files:
        dis,nu,side,a_cell=parse(fp)
        b=a_cell/np.sqrt(2); be=b; Rcut=2.6*b; D=side
        x=rng.uniform(0,side,N); y=rng.uniform(0,side,N)
        epsD=be/(4*pi*(1-nu))
        # --- PBC2 (5x5 images, formules classiques) ---
        E11=np.zeros(N);E22=np.zeros(N);E12=np.zeros(N);mask=np.ones(N,bool)
        for s,xd,yd in dis:
            for n_ in range(-2,3):
                for m_ in range(-2,3):
                    xD,yD=xd+n_*D,yd+m_*D
                    x1=xD-x;x2=yD-y;r2=x1**2+x2**2;df=x1**2-x2**2
                    mask&=r2>=Rcut**2
                    E11+=s*-epsD*x2*(2*x1**2+(1-2*nu)*r2)/r2**2
                    E22+=s* epsD*x2*(df+2*nu*r2)/r2**2
                    E12+=s* epsD*x1*df/r2**2
        Rp.append(np.where(mask,energy(E11,E22,E12,mu,nu),0.).mean())
        # --- Aoufi tel que code / Aoufi corrige (3 images en x) ---
        for target,fn in ((Rc_, 'code'),(Rf,'fixe')):
            E11=np.zeros(N);E22=np.zeros(N);E12=np.zeros(N);mask=np.ones(N,bool)
            for s,xd,yd in dis:
                for n_ in range(-1,2):
                    xD,yD=xd+n_*D,yd
                    mask&=((x-xD)**2+(y-yD)**2)>=Rcut**2
                    if fn=='code':
                        E11+=s*e11_code(D,x,y,xD,yD,nu,be)
                        E22+=s*e22_code(D,x,y,xD,yD,nu,be)
                        E12+=s*e12_code(D,x,y,xD,yD,nu,be)
                    else:
                        a1,a2,a3=eps_wall_fixed(D,x,y,xD,yD,mu,nu,be)
                        E11+=s*a1;E22+=s*a2;E12+=s*a3
            target.append(np.where(mask,energy(E11,E22,E12,mu,nu),0.).mean())
        print(f"  {fp.split('/')[-1]}: PBC2={Rp[-1]:.3e}  code={Rc_[-1]:.3e}  corrige={Rf[-1]:.3e}")
    Rp,Rc_,Rf=map(np.mean,(Rp,Rc_,Rf))
    print(f"\n  facteur Aoufi_code/PBC2    = {Rc_/Rp:.2f}   (le 'x7' du rapport)")
    print(f"  facteur Aoufi_corrige/PBC2 = {Rf/Rp:.3f}  (methode Aoufi validee)")
