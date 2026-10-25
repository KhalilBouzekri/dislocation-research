# -*- coding: utf-8 -*-
"""
Created on Sun Feb 15 14:20:03 2026

@author: romai
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import time
from matplotlib.colors import LogNorm

global vlimxx #variables pour affichage des échelles
global vlimyy
global vlimxy

# Constante pour la précision numérique
EPS = 1e-9
nom_fichier = "Rand_dip_A100_square_edge_b101_g200_L1600_1.dat"  #fichier avec les dislocations

def normalize(v):
    norm = np.linalg.norm(v)
    if norm == 0: 
        return v
    return v / norm

"""
=======================================================================
fonction lecture fichier dislocations et affichage graphique
=======================================================================
"""

def parse_dislocation_file(filepath): 
    data = {}
    dislocations = []
    
    disloc_sense_neg1_x = []
    disloc_sense_neg1_y = []
    disloc_sense_pos1_x = []
    disloc_sense_pos1_y = []
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    # Extraction des paramètres (les 12 premières lignes)
    # On crée un petit utilitaire pour extraire les nombres avant le '#'
    def get_val(line_index):
        clean_line = lines[line_index].split('#')[0].strip()
        return [float(x) for x in clean_line.split()]

    # Mapping selon l'ordre
    l_uvw = np.array(get_val(2))   # ligne 3 (index 2)
    L_uvw = np.array(get_val(3))   # ligne 4
    b_uvw = np.array(get_val(4))   # ligne 5
    g_hkl = np.array(get_val(5))   # ligne 6
    
    cfact = get_val(6)[0]          # ligne 7
    a_cell = get_val(7)[0]         # ligne 8
    side_roi = get_val(8)[0] # Côté de la région d'intérêt [nm]
    step_size_L = get_val(9)[0] # Pas de L
    nu = get_val(10)[0]            # ligne 11 (Poisson)
    num_disloc = int(get_val(11)[0]) # ligne 12 (Nombre de dislocations)
    
    start_disloc_line_index = 13

    #Lecture de la liste des dislocations (à partir de la ligne 14)
    for i in range(num_disloc):
        current_line_index = start_disloc_line_index + i
        if current_line_index < len(lines):
            valeurs = [float(x) for x in lines[current_line_index].split()]
            sense = int(valeurs[0])
            x_coord = valeurs[1]
            y_coord = valeurs[2]
            
            dislocations.append({'sense': sense, 'x': x_coord, 'y': y_coord})
            
            if sense == -1:
                disloc_sense_neg1_x.append(x_coord)
                disloc_sense_neg1_y.append(y_coord)
            elif sense == 1:
                disloc_sense_pos1_x.append(x_coord)
                disloc_sense_pos1_y.append(y_coord)

    
    l_uni = normalize(l_uvw)
    b_vec = b_uvw * (a_cell / 2.0)
    b = np.linalg.norm(b_vec)
    
    bs_len = np.dot(l_uni, b_vec)
    bs_vec = bs_len * l_uni
    be_vec = b_vec - bs_vec
    be_len = np.linalg.norm(be_vec)

    # Affichage des résultats
    print(f"--- Analyse du cristal ---")
    print(f"Paramètre de maille : {a_cell} nm")
    print(f"Vecteur de Burgers (b) : {b_vec}")
    print(f"Partie Vis (Screw) : {bs_len:.4f} nm")
    print(f"Partie Coin (Edge) : {be_len:.4f} nm")
    
    if abs(bs_len) < 1e-9:
        print("Type : Pure COIN")
    elif be_len < 1e-9:
        print("Type : Pure VIS")
    else:
        print("Type : MIXTE")

    print(f"\nNombre de positions lues : {len(dislocations)}")
    """
    # --- PLOT DES DISLOCATIONS ---
    plt.figure(figsize=(10, 10)) # Crée une figure de taille 10x10 pouces
    
    # Scatter plot pour le sens -1 (ex: points bleus)
    plt.scatter(disloc_sense_neg1_x, disloc_sense_neg1_y, 
                color='blue', marker='o', label='Sens -1', alpha=0.7)
    
    # Scatter plot pour le sens 1 (ex: points rouges)
    plt.scatter(disloc_sense_pos1_x, disloc_sense_pos1_y, 
                color='red', marker='x', label='Sens +1', alpha=0.7)
    
    plt.title('Distribution des Dislocations')
    plt.xlabel('Coordonnée X (nm)')
    plt.ylabel('Coordonnée Y (nm)')
    plt.xlim(0, side_roi) # Utilise la 'side' du fichier pour les limites
    plt.ylim(0, side_roi) # Utilise la 'side' du fichier pour les limites
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend() # Affiche la légende (Sens -1, Sens +1)
    plt.gca().set_aspect('equal', adjustable='box') # Garantit un rapport d'aspect égal
    
    plt.show() # Affiche le graphique
    """

    return dislocations, nu, side_roi, b, bs_len, be_len





"""
===================================================================================
fonction de M.Aoufi pour l'affichage de la déformation autour d'une dislocation
===================================================================================
"""
def draw2Dcontour(X,Y,Z,FileName,Title,ContourNumber):  
    plt.figure(0)
    plt.clf()
    plt.grid(True)

    Z/=1e6
    X/=1.0e-6
    Y/=1.0e-6
    MIN=np.min(Z)/3
    MAX=np.max(Z)/3
    CP=plt.contourf(X,Y,Z,ContourNumber,vmin=MIN,vmax=MAX,cmap=cm.jet)
    plt.colorbar(CP)
    plt.axis('equal')
    plt.xlabel(r'$x\,[\mu m]$',fontsize=12)
    plt.ylabel(r'$y,[\mu m]$',fontsize=12)
    plt.title(Title)
    plt.savefig(FileName+'.png',dpi=400)
    plt.show()
    
"""
===================================================================================
fonction pour afficher l'énergie sur la zone d'intérêt
===================================================================================    
"""
    
def draw_energy_contour(X, Y, Z, FileName, Title, ContourNumber=50): 
    plt.figure(figsize=(10, 8)) # Crée une nouvelle figure
    plt.clf()
    plt.grid(True)

    # Convertit les coordonnées de nm en µm pour l'affichage (si side_roi est en nm)
    # X_mu = X / 1000.0 
    # Y_mu = Y / 1000.0

    Z_display = np.maximum(Z, 1e-15) 

    CP = plt.contourf(X, Y, np.log10(Z_display), ContourNumber, cmap=cm.viridis) 
    plt.colorbar(CP, label=r'log$_{10}$(Densité d\'énergie $w$ [J/m$^3$])') 

    plt.axis('equal')
    plt.xlabel(r'$x\,[nm]$',fontsize=12) # Affiche en nm ou µm
    plt.ylabel(r'$y\,[nm]$',fontsize=12) # Affiche en nm ou µm
    plt.title(Title)
    plt.savefig(FileName + '.png', dpi=400)
    plt.show()
   
"""
==================================================================================
Fonctions de M Aoufi
==================================================================================
"""   
def sigma11(D,x,y,xD,yD,mu,nu, bs, be):
    
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi

    sigma =-mu*be/(2*pi*(1-nu)*D)*np.sin(2*pi*Y)
    sigma*=np.cosh(2*pi*X)-np.cos(2*pi*Y)+2*pi*X*np.sinh(2*pi*X)
    sigma/=(np.cosh(2*pi*X)-np.cos(2*pi*Y))**2

    return sigma

def sigma22(D,x,y,xD,yD,mu,nu,bs,be):
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi
    
    sigma =-pi*np.sin(2*pi*Y)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    sigma+=2*X*pi**2*np.sinh(2*pi*X)*np.sin(2*pi*Y)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))**2
    sigma *=mu*be/(2*pi*(1-nu)*D)

    return sigma

def sigma33(D,x,y,xD,yD,mu,nu,bs,be):
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi
    
    sigma =pi*np.sin(2*pi*Y)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    sigma *=-mu*nu*be/(pi*(1-nu)*D)

    return sigma

def sigma12(D,x,y,xD,yD,mu,nu,bs,be):
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi
    
    sigma =2*pi**2*X*(np.cosh(2*pi*X)*np.cos(2*pi*Y)-1)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))**2
    sigma *=mu*be/(2*pi*(1-nu)*D)

    return sigma

def sigma13(D,x,y,xD,yD,mu,nu,bs,be):
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi
    
    sigma =pi*np.sin(2*pi*Y)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    sigma *=-mu*bs/(2*pi*D)

    return sigma

def sigma23(D,x,y,xD,yD,mu,nu,bs,be):
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi
    
    sigma =pi*np.sinh(2*pi*X)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    sigma *=mu*bs/(2*pi*D)

    return sigma

#--Tensor epsilon 
def epsilon12(D,x,y,xD,yD,mu,nu,bs,be):
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi
    
    sigma =2*pi**2*X*(np.cosh(2*pi*X)*np.cos(2*pi*Y)-1)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))**2
    sigma *=be/(4*pi*(1-nu)*D)

    return sigma

def epsilon13(D,x,y,xD,yD,mu,nu,bs,be):
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi
    
    sigma =pi*np.sin(2*pi*Y)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    sigma *=-bs/(4*pi*D)

    return sigma

def epsilon23(D,x,y,xD,yD,mu,nu,bs,be):
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi
    
    sigma =pi*np.sinh(2*pi*X)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    sigma *=bs/(4*pi*D)

    return sigma

def epsilon11(D,x,y,xD,yD,mu,nu,bs,be):
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi
    
    sigma =be*(-pi*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y))-2*X*pi**2*(np.sinh(2*pi*X)*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y))**2
    sigma /=4*pi*(1-nu)*D
    sigma+=(be*nu/(4*pi*(1-nu)*D))*(2*nu*pi*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    

    return sigma

def epsilon22(D,x,y,xD,yD,mu,nu,bs,be):
    X=(x-xD)/D
    Y=(y-yD)/D
    pi=np.pi
    
    sigma =be*(-pi*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y))+2*X*pi**2*(np.sinh(2*pi*X)*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y))**2
    sigma /=4*pi*(1-nu)*D
    sigma+=(-be*nu/(4*pi*(1-nu)*D))*(pi*np.sin(2*pi*Y))/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    

    return sigma

#--Tensor omega 
def omega12(D,xD,yD,mu,nu,NX,NY):
    x=np.linspace(-D,D,NX)
    y=np.linspace(-D,D,NY)
    X,Y=np.meshgrid(x,y)
    pi=np.pi
    
    sigma =pi*np.sinh(2*pi*X)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    sigma *=1.0/(2.0*pi*D)
    
    return X,Y,sigma
    
def omega13(D,xD,yD,mu,nu,NX,NY):
    x=np.linspace(-D,D,NX)
    y=np.linspace(-D,D,NY)
    X,Y=np.meshgrid(x,y)
    pi=np.pi
    
    sigma =pi*np.sin(2*pi*Y)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    sigma *=1/(4*pi*D)

    return X,Y,sigma

def omega23(D,xD,yD,mu,nu,NX,NY):
    x=np.linspace(-D,D,NX)
    y=np.linspace(-D,D,NY)
    X,Y=np.meshgrid(x,y)
    pi=np.pi
    
    sigma =pi*np.sinh(2*pi*X)/(np.cosh(2*pi*X)-np.cos(2*pi*Y))
    sigma *=-1/(4*pi*D)

    return X,Y,sigma

"""
==================================================================================
fonction pour calculer l'énergie du système
==================================================================================
"""

def get_stress_strain_energy(x_coords, y_coords, D, mu, nu, Rc, dislocations, bs, be): 
    """
    x_coords, y_coords : positions réelles (nm)
    Rc : rayon de coupure (nm)
    
    energy_density=0
    for  i in dislocations:
        xD, yD = dislocations[i]["x"],dislocations[i]["y"]
        dist_sq = (x_coords-xD)**2 + (y_coords-yD)**2
        
        s11=sigma11(D, x_coords, y_coords, xD, yD, mu, nu)
        s22=sigma22(D, x_coords, y_coords, xD, yD, mu, nu)
        s33=sigma33(D, x_coords, y_coords, xD, yD, mu, nu)
        s12=sigma12(D, x_coords, y_coords, xD, yD, mu, nu)
        s13=sigma13(D, x_coords, y_coords, xD, yD, mu, nu)
        s23=sigma23(D, x_coords, y_coords, xD, yD, mu, nu)
        e11=epsilon11(D, x_coords, y_coords, xD, yD, mu, nu)
        e22=epsilon22(D, x_coords, y_coords, xD, yD, mu, nu)
        e12=epsilon12(D, x_coords, y_coords, xD, yD, mu, nu)
        e13=epsilon13(D, x_coords, y_coords, xD, yD, mu, nu)
        e23=epsilon23(D, x_coords, y_coords, xD, yD, mu, nu)
        
        if dist_sq<Rc:
            energy_density=0
        else:
            # Dans le cas isotrope simplifié :
            produit = s11*e11 + s22*e22 #termes diagonaux
            produit += 2 * (s12*e12 + s13*e13 + s23*e23) #termes croisés
            energy_density += 0.5 * produit
    
    return energy_density/(D**2)
    """
    
    """
    ======================================================================
    Déformation et contrainte théorique
    ======================================================================
    """
    # Initialisation des champs totaux
    s11_t, s22_t, s12_t, s13_t, s23_t = [np.zeros_like(x_coords) for _ in range(5)]
    e11_t, e22_t, e12_t, e13_t, e23_t = [np.zeros_like(x_coords) for _ in range(5)]
    
    # Masque pour exclure les coeurs de toutes les dislocations en utilisant des booleens
    mask_rc = np.ones_like(x_coords, dtype=bool)
    #préfacteur
    eps_D=be/(4*np.pi*(1-nu))
    eps_nD=bs/(4*np.pi)
    
    for d in dislocations:
        s = d['sense']
        for n in range(-2,3):
            for m in range(-2,3):
                xD, yD = d["x"]+n*D, d["y"]+m*D
                x1=xD-x_coords
                x2=yD-y_coords
                # Mise à jour du masque de coupure
                dist_sq = (x_coords - xD)**2 + (y_coords - yD)**2
                diff_sq = x1**2-x2**2
                mask_rc &= (dist_sq >= Rc**2)
                
                # Somme des champs (Superposition)
                e11_t+=s*-eps_D*x2*(2*x1**2+(1-2*nu)*dist_sq)/dist_sq**2
                e22_t+=s*eps_D*x2*(diff_sq+2*nu*dist_sq)/dist_sq**2
                e12_t+=s*eps_D*x1*diff_sq/dist_sq**2
                e13_t+=s*-eps_nD*x2/dist_sq
                e23_t+=s*eps_nD*x1/dist_sq
    
    """            
    for d in dislocations:
        xD, yD = d["x"], d["y"]
        x1=xD-x_coords
        x2=yD-y_coords
        # Mise à jour du masque de coupure
        dist_sq = (x_coords - xD)**2 + (y_coords - yD)**2
        diff_sq = x1**2-x2**2
        mask_rc &= (dist_sq >= Rc**2)
        
        # Somme des champs (Superposition)
        e11_t+=-eps_D*x2*(2*x1**2+(1-2*nu)*dist_sq)/dist_sq**2
        e22_t+=eps_D*x2*(diff_sq+2*nu*dist_sq)/dist_sq**2
        e12_t+=eps_D*x1*diff_sq/dist_sq**2
        e13_t+=-eps_nD*x2/dist_sq
        e23_t+=eps_nD*x1/dist_sq
    """
    """
    for d in dislocations:
        xD, yD = d["x"], d["y"]
        x1=abs(xD-x_coords)
        x2=abs(yD-y_coords)
        # Mise à jour du masque de coupure
        dist_sq = (x_coords - xD)**2 + (y_coords - yD)**2
        diff_sq = x1**2-x2**2
        mask_rc &= (dist_sq >= Rc**2)
        
        # Somme des champs (Superposition)
        e11_t+=-eps_D*x2*(2*x1**2+(1-2*nu)*dist_sq)/dist_sq**2
        e22_t+=eps_D*x2*(diff_sq+2*nu*dist_sq)/dist_sq**2
        e12_t+=eps_D*x1*diff_sq/dist_sq**2
        e13_t+=-eps_nD*x2/dist_sq
        e23_t+=eps_nD*x1/dist_sq
    """
    E=2*mu*(1+nu)
    nup=nu/(1-2*nu)
    s11_t = E/(1+nu) * (e11_t + nup*(e11_t+e22_t)) #détermination à l'aide de la loi de Hooke pour éviter les erreurs de signe (j'obtenais une énergie négative ce qui est incohérent)
    s22_t = E/(1+nu) * (e22_t + nup*(e11_t+e22_t))
    s12_t = E/(1+nu) * (e12_t)
    s13_t = E/(1+nu) * (e13_t)
    s23_t = E/(1+nu) * (e23_t)
    
    # Produit contracté sigma:epsilon (e33=0)
    produit = s11_t*e11_t + s22_t*e22_t + 2*(s12_t*e12_t + s13_t*e13_t + s23_t*e23_t)
    w = 0.5 * produit
    
    
    
    # On applique le rayon de coupure (énergie = 0 dans le coeur)
    return np.where(mask_rc, w, 0.0) #renvoie la valeur de l'énergie sur tous les points sauf trop proche d'une dislocation

def get_stress_strain_energy_Aoufi(x_coords, y_coords, D, mu, nu, Rc, dislocations, bs, be):
    """
    =====================================================================
    Fonctions M Aoufi
    =====================================================================
    """
    
    # Initialisation des champs totaux
    s11_t, s22_t, s12_t, s13_t, s23_t = [np.zeros_like(x_coords) for _ in range(5)]
    e11_t, e22_t, e12_t, e13_t, e23_t = [np.zeros_like(x_coords) for _ in range(5)]
    
    # Masque pour exclure les coeurs de toutes les dislocations en utilisant des booleens
    mask_rc = np.ones_like(x_coords, dtype=bool)
    
    """
    for d in dislocations:
        for m in range(-2,3):
            
            xD, yD = d["x"], d["y"]+m*D
            # Mise à jour du masque de coupure
            dist_sq = (x_coords - xD)**2 + (y_coords - yD)**2
            mask_rc &= (dist_sq >= Rc**2)
                
            # Somme des champs (Superposition)
            e11_t+=epsilon11(D, x_coords, y_coords, xD, yD, mu, nu, bs, be)
            e22_t+=epsilon22(D, x_coords, y_coords, xD, yD, mu, nu, bs, be)
            e12_t+=epsilon12(D, x_coords, y_coords, xD, yD, mu, nu, bs, be)
            e13_t+=epsilon13(D, x_coords, y_coords, xD, yD, mu, nu, bs, be)
            e23_t+=epsilon23(D, x_coords, y_coords, xD, yD, mu, nu, bs, be)
            
    """
    for d in dislocations:
        for n in range(-1,2):
            s = d['sense']
            
                    
            xD, yD = d["x"]+n*D, d["y"]
            # Mise à jour du masque de coupure
            dist_sq = (x_coords - xD)**2 + (y_coords - yD)**2
            mask_rc &= (dist_sq >= Rc**2)
                        
            # Somme des champs (Superposition)
            e11_t+=s*epsilon11(D, x_coords, y_coords, xD, yD, mu, nu, bs, be)
            e22_t+=s*epsilon22(D, x_coords, y_coords, xD, yD, mu, nu, bs, be)
            e12_t+=s*epsilon12(D, x_coords, y_coords, xD, yD, mu, nu, bs, be)
            e13_t+=s*epsilon13(D, x_coords, y_coords, xD, yD, mu, nu, bs, be)
            e23_t+=s*epsilon23(D, x_coords, y_coords, xD, yD, mu, nu, bs, be)
            
    E=2*mu*(1+nu)
    nup=nu/(1-2*nu)
    s11_t = E/(1+nu) * (e11_t + nup*(e11_t+e22_t)) #détermination à l'aide de la loi de Hooke pour éviter les erreurs de signe (j'obtenais une énergie négative ce qui est incohérent)
    s22_t = E/(1+nu) * (e22_t + nup*(e11_t+e22_t))
    s12_t = E/(1+nu) * (e12_t)
    s13_t = E/(1+nu) * (e13_t)
    s23_t = E/(1+nu) * (e23_t)


    
    # Produit contracté sigma:epsilon (e33=0)
    produit = s11_t*e11_t + s22_t*e22_t + 2*(s12_t*e12_t + s13_t*e13_t + s23_t*e23_t)
    w = 0.5 * produit
    # On applique le rayon de coupure (énergie = 0 dans le coeur)
    return np.where(mask_rc, w, 0.0) #renvoie la valeur de l'énergie sur tous les points sauf trop proche d'une dislocation

def plot_periodic_epsilon_fields(dislocations, L, be, nu, Rc, res=600):   
    """
    Trace les champs epsilon périodiques (somme 3x3 ou 5x5) sur la boîte centrale. Il suffit de modifier n et m
    L : Taille de la ROI (side_roi)
    res : Résolution de la grille
    """
    global vlimxx
    global vlimyy
    global vlimxy
    #Création de la grille sur la boîte centrale [0, L]
    x = np.linspace(0, L, res)
    y = np.linspace(0, L, res)
    #x = np.random.uniform(0, side_roi, res)
    #y = np.random.uniform(0, side_roi, res)
    X_grid, Y_grid = np.meshgrid(x, y)

    # Initialisation des champs totaux
    exx_t = np.zeros_like(X_grid)
    eyy_t = np.zeros_like(X_grid)
    exy_t = np.zeros_like(X_grid)
    
    C = be / (4 * np.pi * (1 - nu))
    
    #Boucle sur les 25 cellules (Somme directe des images)
    #On parcourt n, m de -2 à 2 pour couvrir les 24 voisins + le centre
    for n in range(-2,3):
        for m in range(-2,3):
            period_x = n * L
            period_y = m * L
            
            for d in dislocations:
                xD_img = d["x"] + period_x
                yD_img = d["y"] + period_y
                
                # Coordonnées relatives à la dislocation (ou son image)
                X1 = X_grid - xD_img
                X2 = Y_grid - yD_img
                R2 = X1**2 + X2**2
                
                # Masquage du coeur pour éviter les divisions par zéro
                # On utilise une petite valeur de sécurité ou np.nan
                R2_safe = np.where(R2 < Rc**2, np.nan, R2)
                R4_safe = R2_safe**2
                
                # Formules analytiques de déformation (Epsilon)
                exx_t += -C * (X2 / R4_safe) * (2*X1**2 + (1 - 2*nu)*R2_safe)
                eyy_t += C * (X2 / R4_safe) * ((X1**2 - X2**2) + 2*nu*R2_safe)
                exy_t += C * (X1 * (X1**2 - X2**2) / R4_safe)

     #Visualisation
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fields = [exx_t, eyy_t, exy_t]
    titles = [r'Theoretical $\varepsilon_{xx}$ periodic field ', 
              r'Theoretical $\varepsilon_{yy}$ periodic field', 
              r'Theoretical $\varepsilon_{xy}$ periodic field']
    
    vlimxx=np.nanquantile(np.abs(exx_t), 0.98) #utilisation de variables globales pour avoir les mêmes échelles sur le graphique
    vlimyy=np.nanquantile(np.abs(eyy_t), 0.98)
    vlimxy=np.nanquantile(np.abs(exy_t), 0.98)
    vlim=[vlimxx,vlimyy,vlimxy]

    for ax, field, title, vlim in zip(axes, fields, titles, vlim):
        # On définit une échelle symétrique pour le contraste (quantiles pour éviter les pics du coeur)
        
        
        im = ax.imshow(field, extent=[0, L, 0, L], origin='lower', 
                       cmap='RdBu_r', vmin=-vlim, vmax=vlim)
        
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('x [nm]')
        ax.set_ylabel('y [nm]')
        plt.colorbar(im, ax=ax, label='Strain')
        
        
        for d in dislocations:
            ax.plot(d["x"], d["y"], 'ko', markersize=1, alpha=0.5)

    plt.tight_layout()
    plt.show()

def plot_Aoufi_epsilon_fields(dislocations, L, be, bs, nu, mu, Rc, res=600):
    """
    Trace les champs epsilon sur la boîte centrale (milieu infini).
    L : Taille de la ROI (side_roi)
    res : Résolution de la grille
    """
    global vlimxx
    global vlimyy
    global vlimxy
    #Création de la grille sur la boîte centrale [0, L]
    res=int(res)
    x = np.linspace(0, L, res)
    y = np.linspace(0, L, res)
    #x = np.random.uniform(0, side_roi, res)
    #y = np.random.uniform(0, side_roi, res)
    X_grid, Y_grid = np.meshgrid(x, y)

    # Initialisation des champs totaux
    exx_t = np.zeros_like(X_grid)
    eyy_t = np.zeros_like(X_grid)
    exy_t = np.zeros_like(X_grid)
    
    # Initialisation d'un masque global pour les cœurs
    mask_global = np.ones_like(X_grid, dtype=bool)
    #Boucle simple sur les 100 dislocations (sans images périodiques)
    for d in dislocations:
        for m in [-1, 0, 1]: # Répétition à gauche (n=-1), centre (0), droite (1)
            # On ne répète pas sur y car les équations AA le font déjà nativement
            xD = d["x"] 
            yD = d["y"] + m*L
            exx_t += epsilon11(L, X_grid, Y_grid, xD, yD, mu, nu, bs, be)
            eyy_t += epsilon22(L, X_grid, Y_grid, xD, yD, mu, nu, bs, be)
            exy_t += epsilon12(L, X_grid, Y_grid, xD, yD, mu, nu, bs, be)
        
            # Mise à jour du masque de coupure
            dist_sq = (X_grid - xD)**2 + (Y_grid - yD)**2
            mask_global &= (dist_sq >= Rc**2)
        
        
        

    # On masque les cœurs pour la clarté visuelle
    exx_t[~mask_global] = np.nan
    eyy_t[~mask_global] = np.nan
    exy_t[~mask_global] = np.nan

    #Visualisation
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fields = [exx_t, eyy_t, exy_t]
    titles = [r'M.Aoufi $\varepsilon_{xx}$ field ', 
              r'M.Aoufi $\varepsilon_{yy}$ field', 
              r'M.Aoufi $\varepsilon_{xy}$ field']
    vlim=[vlimxx,vlimyy,vlimxy]

    for ax, field, title, vlim in zip(axes, fields, titles, vlim):
        # Échelle de couleur basée sur la distribution des données (98ème percentile)
        #vlim = np.nanquantile(np.abs(field), 0.98)
        
        im = ax.imshow(field, extent=[0, L, 0, L], origin='lower', 
                       cmap='RdBu_r', vmin=-vlim, vmax=vlim)
        
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('x [nm]')
        ax.set_ylabel('y [nm]')
        plt.colorbar(im, ax=ax, label='Strain')
        
        # Point noir pour chaque dislocation
        for d in dislocations:
            ax.plot(d["x"], d["y"], 'ko', markersize=0.8, alpha=0.3)

    plt.tight_layout()
    plt.show()





"""
#--parameters
D=5.0e-6
xD=0
yD=0
mu=24e3 #aluminium
nu=0.33 #
NX=80
NY=80
"""
mu=2.6E10 #aluminium


dislocations, nu, side_roi, b, bs, be = parse_dislocation_file(nom_fichier)
Rc = 2.6*b  
#%%

"""
=======================================================
Etude des temps de calcul et de la convergence
=======================================================
"""

# --- PARAMÈTRES DE CALCUL ---
Rc = 2.6*b        # Rayon de coupure en nm (ex: 1.5 * b)
D_period = side_roi # On suppose que la période est la taille de la ROI

Egrid=[]
Emc=[]
n_points_grille = []
n_points_mc = []
debut=time.time()

for i in range(30):
    start_grille = time.time()
    #Rc = b*(i/10)+2*b
    # --- MÉTHODE 1 : GRILLE UNIFORME ---
    NX, NY = 10*(i+1), 10*(i+1) # Augmenter pour plus de précision
    #NX, NY = 1000, 1000 # Augmenter pour plus de précision
    n_points_grille.append(NX * NY)
    x_lin = np.linspace(0, side_roi, NX)
    y_lin = np.linspace(0, side_roi, NY)
    X_grid, Y_grid = np.meshgrid(x_lin, y_lin)
    dA = (x_lin[1]-x_lin[0]) * (y_lin[1]-y_lin[0])
    
    w_grid = get_stress_strain_energy(X_grid, Y_grid, D_period, mu, nu, Rc, dislocations, bs, be)
    E_den_grille = np.sum(w_grid)/(NX*NY)
    
    end_grille = time.time() #durée de calcul
    duree_grille = end_grille - start_grille
    print(f"Grille ({NX}x{NY} pts) : durée ({duree_grille} s)")
    
    
    # --- MÉTHODE 2 : MONTE CARLO ---
    N_mc = NX*NY # Nombre de points aléatoires
    n_points_mc.append(N_mc)
    start_mc = time.time()
    #N_mc = 1000000 # Nombre de points aléatoires
    x_rand = np.random.uniform(0, side_roi, N_mc)
    y_rand = np.random.uniform(0, side_roi, N_mc)
    
    w_mc = get_stress_strain_energy(x_rand, y_rand, D_period, mu, nu, Rc, dislocations, bs, be)
    E_den_mc =  np.mean(w_mc)
    Egrid.append(E_den_grille)
    Emc.append(E_den_mc)
    
    end_mc = time.time() #durée de calcul
    duree_mc = end_mc - start_mc
    print(f"Monte Carlo ({N_mc} pts) : durée ({duree_mc} s)")
fin=time.time()
print(fin-debut)

# --- AFFICHAGE DES RÉSULTATS ---
print("\n" + "="*30)
print(f"Total Energy")
print(f"Grille ({NX}x{NY}) : {E_den_grille:.6e} J/m^3")
print(f"Monte Carlo ({N_mc} pts) : {E_den_mc:.6e} J/m^3")
print(f"Différence : {abs(E_den_grille - E_den_mc)/E_den_grille:.2%}")
print("="*30)

#Visualiser la densité d'énergie
plt.figure(figsize=(8,6))
plt.contourf(X_grid, Y_grid, w_grid, levels=50, cmap='viridis')
plt.colorbar(label='Densité d\'énergie w (J/m^3)')
plt.title('Carte de densité d\'énergie élastique')
plt.show()

draw_energy_contour(X_grid, Y_grid, w_grid, 'energy_density_map', 'Densité d\'énergie élastique du réseau de dislocations', ContourNumber=50)


plt.figure(figsize=(10, 6))
plt.plot(n_points_grille, Egrid, label="Grid Method", color='blue', marker='o')
plt.plot(n_points_mc, Emc, label="Monte-Carlo Method", color='red', linestyle='--', marker='x')
plt.xscale('log') # Echelle log pour l'axe X
plt.title("Convergence of Energy Density")
plt.xlabel("Number of calculation points (Log scale)")
plt.ylabel("Energy Density (J/m^3)")
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.5)
plt.show()


"""

#--drawing Tensor sigma 
X,Y,Z=sigma11(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'sigma11','$\sigma_{11}(x,y)$',40)

X,Y,Z=sigma22(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'sigma22','$\sigma_{22}(x,y)$',40)

X,Y,Z=sigma33(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'sigma33','$\sigma_{33}(x,y)$',40)

X,Y,Z=sigma12(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'sigma12','$\sigma_{12}(x,y)$',40)

X,Y,Z=sigma13(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'sigma13','$\sigma_{13}(x,y)$',40)

X,Y,Z=sigma23(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'sigma23','$\sigma_{23}(x,y)$',40)

#--drawing Tensor epsilon
X,Y,Z=epsilon12(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'epsilon12','$\epsilon_{12}(x,y)$',40)

X,Y,Z=epsilon13(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'epsilon13','$\epsilon_{13}(x,y)$',40)
 
X,Y,Z=epsilon23(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'epsilon23','$\epsilon_{23}(x,y)$',40)
 

#--drawing Tensor omega
X,Y,Z=omega12(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'omega12','$\omega_{12}(x,y)$',40)

X,Y,Z=omega13(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'omega13','$\omega_{13}(x,y)$',40)


X,Y,Z=omega23(D,xD,yD,mu,nu,NX,NY)
draw2Dcontour(X,Y,Z,'omega23','$\omega_{23}(x,y)$',40)

"""
#%%

x = np.linspace(-10, 10, 200)
y = np.linspace(-10, 10, 200)
X1, X2 = np.meshgrid(x, y)

"""
Affichage des formules espilon données théorique 
"""
R2 = X1**2 + X2**2
rc = 0.5
C = be / (4 * np.pi * (1 - nu))
exx = -C * (X2 / R2**2) * (2*X1**2 + (1 - 2*nu)*R2)
eyy = C * (X2 / R2**2) * ((X1**2 - X2**2) + 2*nu*R2)
exy = C * (X1 * (X1**2 - X2**2) / R2**2)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fields = [exx, eyy, exy]
titles = [r'$\varepsilon_{xx}$ théorique', r'$\varepsilon_{yy}$ théorique', r'$\varepsilon_{xy}$ théorique']

for ax, field, title in zip(axes, fields, titles):
        # Utilisation d'une échelle symétrique pour bien voir les lobes
    v_lim = np.nanquantile(np.abs(field), 0.95)
    im = ax.imshow(field, extent=[-10, 10, -10, 10], origin='lower',cmap='seismic', vmin=-v_lim, vmax=v_lim)
    ax.set_title(title, fontsize=16)
    ax.set_xlabel('$x_1$ (nm)')
    ax.set_ylabel('$x_2$ (nm)')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()

"""
Affichage des espilon de M. Aoufi
"""

exx2=epsilon11(20, X1, X2, 0, 0, mu, nu, bs, be)
eyy2=epsilon22(20, X1, X2, 0, 0, mu, nu, bs, be)
exy2=epsilon12(20, X1, X2, 0, 0, mu, nu, bs, be)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fields = [exx2, eyy2, exy2]
titles = [r'$\varepsilon_{xx}$ M.Aoufi', r'$\varepsilon_{yy}$ M.Aoufi', r'$\varepsilon_{xy}$ M.Aoufi']

for ax, field, title in zip(axes, fields, titles):
        # Utilisation d'une échelle symétrique pour bien voir les lobes
    v_lim = np.nanquantile(np.abs(field), 0.95)
    im = ax.imshow(field, extent=[-10, 10, -10, 10], origin='lower',cmap='seismic', vmin=-v_lim, vmax=v_lim)
    ax.set_title(title, fontsize=16)
    ax.set_xlabel('$x_1$ (nm)')
    ax.set_ylabel('$x_2$ (nm)')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()

"""
Différence entre les deux
"""

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fields = [exx2-exx, eyy2-eyy, exy2-exy]
titles = [r'$\varepsilon_{xx}$ différence', r'$\varepsilon_{yy}$ différence', r'$\varepsilon_{xy}$ différence']

for ax, field, title in zip(axes, fields, titles):
        # Utilisation d'une échelle symétrique pour bien voir les lobes
    v_lim = np.nanquantile(np.abs(field), 0.95)
    im = ax.imshow(field, extent=[-10, 10, -10, 10], origin='lower',cmap='seismic', vmin=-v_lim, vmax=v_lim)
    ax.set_title(title, fontsize=16)
    ax.set_xlabel('$x_1$ (nm)')
    ax.set_ylabel('$x_2$ (nm)')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()


#%%
"""
=========================================================
Tracé des champs de déformation solution périodique + solution M.Aoufi
=========================================================
"""
deb_per=time.time()
plot_periodic_epsilon_fields(dislocations, side_roi, be, nu, Rc)
fin_per=time.time()
print(fin_per-deb_per)
deb_Aoufi=time.time()
plot_Aoufi_epsilon_fields(dislocations, side_roi, be, bs, nu, mu, Rc)
fin_Aoufi=time.time()
print(fin_Aoufi-deb_Aoufi)

#K = module de cisaillementr

#%%
"""
====================================================================================
 --- CONFIGURATION DE L'ÉTUDE AVEC METHODE MONTE CARLO ---
====================================================================================
"""
n_fichiers = 100
#iterations_points = [100000,300000,600000,1000000]
iterations_points=[50,100,500,1000,10000,50000,100000]
base_points_mc = 100000

# Matrices pour stocker les résultats : [Fichier, Itération_N]
results_energy = np.zeros((n_fichiers, len(iterations_points)))
n_points_mc = []

# On définit les nombres de points une seule fois
for j in iterations_points:
    n_points_mc.append(j)

print(f"Début de l'étude sur {n_fichiers} fichiers...")
start_global = time.time()

for f_idx in range(n_fichiers):
    # 1. Chargement dynamique du fichier (adapte le nom de tes fichiers ici)
    # Exemple : "config_1.dat", "config_2.dat" ...
    nom_f = f"Rand_dip_A100_square_edge_b101_g200_L1600_{f_idx + 1}.dat" 
    
    try:
        
        
        dislocations, nu, side_roi, b, bs, be = parse_dislocation_file(nom_f)
        D_period = side_roi
        Rc = 2.6 * b
    except FileNotFoundError:
        print(f"Fichier {nom_f} non trouvé, passage au suivant.")
        continue

    # 2. Boucle de convergence Monte Carlo pour ce fichier
    for j, N_mc in enumerate(n_points_mc):
        
        # Tirage aléatoire des points
        x_rand = np.random.uniform(0, side_roi, N_mc)
        y_rand = np.random.uniform(0, side_roi, N_mc)
        
        # Calcul de l'énergie (ta fonction optimisée avec masquage)
        #w_mc = get_stress_strain_energy(x_rand, y_rand, D_period, mu, nu, Rc, dislocations, bs, be)
        w_mc = get_stress_strain_energy_Aoufi(x_rand, y_rand, D_period, mu, nu, Rc, dislocations, bs, be)
        
        # Stockage de l'énergie moyenne (J/m^3)
        
        results_energy[f_idx, j] = np.mean(w_mc)
        print(results_energy[f_idx, j])
        print(f"nbr point {N_mc}", nom_f)

    if (f_idx + 1) % 10 == 0:
        print(f"Progression : {f_idx + 1}/{n_fichiers} fichiers traités.")

end_global = time.time()
print(f"Terminé en {end_global - start_global:.2f} s")
#%%
"""
==================================================================================
# --- Affichage de la méthode Monte-Carlo ---
==================================================================================
"""
# Moyenne et écart-type sur les 100 fichiers pour chaque N
mean_convergence = np.mean(results_energy,axis=0)
std_convergence = np.std(results_energy,axis=0)
print(mean_convergence)
print(std_convergence)

# --- VISUALISATION ---
plt.figure(figsize=(10, 6))

# On trace la moyenne avec une zone d'ombre pour l'écart-type (intervalle de confiance)
plt.plot(n_points_mc, mean_convergence, 'b-o', label="Mean Energy (100 files)")
plt.fill_between(n_points_mc, 
                 mean_convergence - std_convergence, 
                 mean_convergence + std_convergence, 
                 color='blue', alpha=0.2, label="Standard Deviation ($\sigma$)")

plt.xscale('log')
plt.xlabel("Number of nodes ($N$)")
plt.ylabel("Elastic Energy Density ($J/m^3$)")
plt.title("Monte Carlo Convergence and Statistical Stability (100 files)")
plt.legend()
plt.grid(True, which="both", alpha=0.5)
plt.show()
#%%
"""
==================================================================================
 --- CONFIGURATION DE L'ÉTUDE AVEC METHODE GRILLE ---
==================================================================================
"""
n_fichiers = 100
iterations_grille = [10,50,100,200,300]  
base_res = 100          # Résolution de départ (100x100)

# Matrices pour stocker les résultats : [Fichier, Résolution]
results_energy_grid = np.zeros((n_fichiers, len(iterations_grille)))
n_points_grille = []

print(f"Début de l'étude sur {n_fichiers} fichiers (Méthode Grille)...")
start_global = time.time()

for f_idx in range(n_fichiers):
    i=0
    
    nom_f = f"Rand_dip_A100_square_edge_b101_g002_R1000_{f_idx + 1}.dat" 
    
    try:
        dislocations, nu, side_roi, b, bs, be = parse_dislocation_file(nom_f)
        D_period = side_roi
        Rc = 2,6 * b
    except FileNotFoundError:
        continue

    
    for j in iterations_grille:
        # Augmentation de la résolution à chaque itération
        NX = j
        NY = j
        
        if f_idx == 0: # On enregistre le nombre de points une seule fois
            n_points_grille.append(NX * NY)
            
        # Création de la grille uniforme
        x_lin = np.linspace(0, side_roi, NX)
        y_lin = np.linspace(0, side_roi, NY)
        X_grid, Y_grid = np.meshgrid(x_lin, y_lin)
        
        # Calcul de l'énergie (ta fonction optimisée)
        w_grid = get_stress_strain_energy(X_grid, Y_grid, D_period, mu, nu, Rc, dislocations, bs, be)
        
        # Estimation de l'énergie moyenne par sommation
        # On divise par le nombre total de points pour avoir la moyenne spatiale
        results_energy_grid[f_idx, i] = np.sum(w_grid) / (NX * NY)
        i+=1
        print(f"nbr point {NX}x{NY}", nom_f)

    if (f_idx + 1) % 10 == 0:
        print(f"Progression : {f_idx + 1}/{n_fichiers} fichiers traités.")

end_global = time.time()
print(f"Terminé en {end_global - start_global:.2f} s")

# --- ANALYSE STATISTIQUE ---
mean_grid = np.mean(results_energy_grid, axis=0)
std_grid = np.std(results_energy_grid, axis=0)

#%%

"""
==================================================================================
# --- Affichage de la méthode grille ---
==================================================================================
"""
# Moyenne et écart-type sur les 100 fichiers pour chaque N
mean_convergence = np.mean(results_energy_grid,axis=0)
std_convergence = np.std(results_energy_grid,axis=0)
print(mean_convergence)
print(std_convergence)

# --- VISUALISATION ---
plt.figure(figsize=(10, 6))

# On trace la moyenne avec une zone d'ombre pour l'écart-type (intervalle de confiance)
plt.plot(iterations_grille, mean_convergence, 'b-o', label="Énergie moyenne (100 fichiers)")
plt.fill_between(iterations_grille, 
                 mean_convergence - std_convergence, 
                 mean_convergence + std_convergence, 
                 color='blue', alpha=0.2, label="Écart-type ($\sigma$)")

plt.xscale('log')
plt.xlabel("Nombre de points Grille ($Nx$ et $Ny$)")
plt.ylabel("Densité d'énergie élastique ($J/m^3$)")
plt.title("Convergence Grille et Stabilité Statistique (100 fichiers)")
plt.legend()
plt.grid(True, which="both", alpha=0.5)
plt.show()

#%%
Rc=2.6*b
def energy_borbely(rho, mu, b, Rc):
    """
    Calcule l'énergie selon le modèle de Borbély (2023).
    """
    K = mu/(1-nu)

    prefactor = (mu * b**2) / (4 * np.pi * (1 - nu))
    w_theo = K * b**2*rho/(4*np.pi) * np.log(100/Rc)
    return w_theo


area = side_roi**2
rho_simu = len(dislocations) / area
#rho_simu=2.7
E_ref_borbely = energy_borbely(rho_simu, mu, b, Rc) 
print(E_ref_borbely)
#%%
def plot_dislocations(filename):
    # On charge les données en sautant l'en-tête (13 lignes dans ton fichier)
    # Colonne 0 : Sens (+1 ou -1), Col 1 : X (nm), Col 2 : Y (nm)
    data = np.loadtxt(filename, skiprows=13)
    
    senses = data[:, 0]
    x = data[:, 1]
    y = data[:, 2]

    plt.figure(figsize=(8, 8))
    
    # On sépare les positives et les négatives pour mettre des marqueurs différents
    pos = (senses == 1)
    neg = (senses == -1)

    plt.scatter(x[pos], y[pos], marker='^', color='red', label='Positive (1)', s=40)
    plt.scatter(x[neg], y[neg], marker='v', color='blue', label='Negative (-1)', s=40)

    # Configuration du graphique
    plt.title(f"Dislocation arrangment")
    plt.xlabel("X (nm)")
    plt.ylabel("Y (nm)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.axis('equal') # Important pour ne pas déformer les distances
    
    # On zoome sur un coin pour voir les dipôles si la densité est trop forte
    # plt.xlim(0, 400) 
    # plt.ylim(0, 400)

    plt.show()

# Utilisation
plot_dislocations("Rand_dip_A100_square_edge_b101_g200_L1600_1.dat")
#%%
"""
==============================================================================
Affichage de la densité d'énergie'
==============================================================================
"""

def plot_energy_comparison(X, Y, W_num, W_aoufi, dislocations):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Paramètres d'affichage
    cmap = 'inferno'
    
    # conditions périodiques
    im1 = ax1.pcolormesh(X, Y, W_num, norm=LogNorm(1, vmax=1e8), cmap=cmap, shading='auto')
    ax1.set_title("PBC2")
    fig.colorbar(im1, ax=ax1, label="Energy $J/m^3$")
    
    # formules M Aoufi
    im2 = ax2.pcolormesh(X, Y, W_aoufi, norm=LogNorm(vmin=1, vmax=1e8), cmap=cmap, shading='auto')
    ax2.set_title("Aoufi functions")
    fig.colorbar(im2, ax=ax2, label="Energy $J/m^3$")

    #position dislocations
    for ax in [ax1, ax2]:
        x_pos = [d['x'] for d in dislocations]
        y_pos = [d['y'] for d in dislocations]
        ax.scatter(x_pos, y_pos, s=5, c='white', alpha=0.3)
        ax.set_aspect('equal')
        ax.set_xlabel("X (nm)")
        ax.set_ylabel("Y (nm)")

    plt.tight_layout()
    plt.show()
    
dislocations, nu, side_roi, b, bs_len, be_len = parse_dislocation_file("Rand_dip_A100_square_edge_b101_g200_L1600_1.dat")
D = 1600 
mu = 2.6E10     

Rc = 2.6 * b


N = 200  
x = np.linspace(0, D, N)
y = np.linspace(0, D, N)
X, Y = np.meshgrid(x, y)


be=b
bs=0

W_num= get_stress_strain_energy(X, Y, D, mu, nu, Rc, dislocations, bs, be)

print(np.sum(W_num) / (N*N))
W_aoufi = get_stress_strain_energy_Aoufi(X, Y, D, mu, nu, Rc, dislocations, bs, be)
print(np.sum(W_aoufi) / (N*N))

plot_energy_comparison(X, Y, W_num, W_aoufi, dislocations)


