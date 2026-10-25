import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

# --- CONFIGURATION ---
path = 'C:/Users/romai/OneDrive/Documents/resu/_sans_cutoff_g200 v2'  # Dossier contenant vos fichiers .dat
files = glob.glob(os.path.join(path, "*.dat"))

plt.figure(figsize=(12, 8))
A=[]

for file in files:

        
    df = pd.read_csv(file, sep='\s+', comment='#', header=None, skiprows=12)
    L = df.iloc[:, 0].values
    cos_avg = df.iloc[:, [1, 5, 9, 13, 17]].mean(axis=1).values #cos1, cos2, cos3, cos4, cos5
    sin_avg = df.iloc[:, [3, 7, 11, 15, 19]].mean(axis=1).values#sin1, sin2, sin3, sin4, sin5
            
    A_pos = cos_avg + 1j * sin_avg
    A_neg = cos_avg[::-1] - 1j * sin_avg[::-1]
    
    A_total = np.concatenate([A_neg, A_pos])
    intensity = np.abs(np.fft.fftshift(np.fft.ifft(A_total)))
        
        
    dL = L[1] - L[0]
    q = np.fft.fftshift(np.fft.fftfreq(len(A_total), d=dL)) * 2 * np.pi
    mask = (q != 0)
    q_plot = q[mask]
    int_plot = intensity[mask]
    
    i_max = np.max(int_plot)
    i_normalized = int_plot / i_max
    
    plt.plot(q_plot, i_normalized, alpha=0.8)
    A.append(A_total)
        



A_moy=np.mean(A,axis=0)
intensity = np.abs(np.fft.fftshift(np.fft.ifft(A_moy)))
qmoy=np.fft.fftshift(np.fft.fftfreq(len(A_moy), d=dL)) * 2 * np.pi
mask = (qmoy != 0)
q_plot = qmoy[mask]
int_plot = intensity[mask]
i_max = np.max(int_plot)
i_normalized = int_plot / i_max
plt.plot(q_plot, i_normalized, alpha=0.8,color='black', linewidth=3)


plt.yscale('log')
plt.xlabel('q (nm$^{-1}$')
plt.ylabel('Intensité I(q)/Imax (u.a.)')
plt.title('Reconstruction de l\'intensité : $I(q)/Imax$ en fonction de $q$')
plt.grid(True, which="both", ls="-", alpha=0.2)

plt.tight_layout()


plt.show()
#%%

half_max = 0.5
indices_au_dessus = np.where(i_normalized >= half_max)[0] #renvoie les indices de i_normalized où on est au-dessus de half_max

if len(indices_au_dessus) > 0:
    q_gauche = q_plot[indices_au_dessus[0]]
    q_droite = q_plot[indices_au_dessus[-1]]
    

    fwhm_q = q_droite - q_gauche #taille du pic
    print(f"La FWHM est de : {fwhm_q:.4f} nm")
    
#%%

path = 'C:/Users/romai/OneDrive/Documents/Projet Recherche/calcul LPA/g202'
files = glob.glob(os.path.join(path, "*.txt"))
print(files)
n_harmonics = 5
colors = ['black', 'blue', 'red', 'green', 'purple']
half_max = 0.5
fwhm=[]

harmonics_data = {i: [] for i in range(1, n_harmonics + 1)}


for file in files:
    try:
        df = pd.read_csv(file, sep='\s+', comment='#', header=None, skiprows=12)
        if df.empty: continue
        
        L = df.iloc[:, 0].values
        for h in range(1, n_harmonics + 1):
            idx_cos = (h - 1) * 4 + 1
            idx_sin = (h - 1) * 4 + 3
            
            A_L = df.iloc[:, idx_cos].values + 1j * df.iloc[:, idx_sin].values
            harmonics_data[h].append(A_L)
            
    except Exception as e:
        print(f"Erreur sur {os.path.basename(file)} : {e}")


plt.figure(figsize=(12, 8))

for h in range(1, n_harmonics + 1):
    A_avg = np.mean(harmonics_data[h], axis=0)
    A_total = np.concatenate([np.conj(A_avg[::-1]), A_avg])
    intensity = np.abs(np.fft.fftshift(np.fft.fft(A_total)))
    dL = L[1] - L[0]
    q = np.fft.fftshift(np.fft.fftfreq(len(A_total), d=dL)) 

    mask = (q != 0)
    q_h = q[mask]
    i_h = intensity[mask] / np.max(intensity[mask])
    
    """
    Calcul de la FWHM
    """
    
    center_idx = np.argmax(i_h)
    q_gauche = q_h[:center_idx]
    i_gauche = i_h[:center_idx]
    
    q_droit = q_h[center_idx:]
    i_droit = i_h[center_idx:]
    
    idx_l = np.where(i_gauche < 0.5)[0][-1]
    q1, q2 = q_gauche[idx_l], q_gauche[idx_l + 1]
    i1, i2 = i_gauche[idx_l], i_gauche[idx_l + 1]
    q_interp_gauche = q1 + (0.5 - i1) * (q2 - q1) / (i2 - i1)
    
    idx_r = np.where(i_droit < 0.5)[0][0]
    q3, q4 = q_droit[idx_r - 1], q_droit[idx_r]
    i3, i4 = i_droit[idx_r - 1], i_droit[idx_r]
    q_interp_droit = q3 + (0.5 - i3) * (q4 - q3) / (i4 - i3)
    
    fwhm.append(q_interp_droit - q_interp_gauche)
    fwhm_precise = q_interp_droit - q_interp_gauche
    print(f"Harmonique {h}g : FWHM = {fwhm_precise:.6f} nm^-1")

    plt.plot(q_h, i_h, color=colors[h-1], linewidth=2.5, label=f'Harmonique {h}g')


plt.yscale('log')
plt.xlim(-0.16, 0.16) # Zoom sur le centre pour voir l'élargissement
plt.ylim(10E-5,1)
plt.xlabel('q (nm$^{-1}$)', fontsize=12)
plt.ylabel('I / I$_{max}$', fontsize=12)
plt.title('Intensity Profiles by Harmonic (Average of All Files)', fontsize=14)
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.legend()
plt.tight_layout()
plt.show()
#%%



C = 0.266310 
a=0.40494
C2=0.528000
nu=0.345
mu=2.6E10

g_norm1 = 2/a #norme de g 2 0 0
g_norm2 = np.sqrt(8)/a

# FWHM pour les deux séries (en nm^-1)
fwhm_1 = [0.005345, 0.009958, 0.014301, 0.019317, 0.024011] #g 2 0 0
fwhm_2 = [0.009017, 0.018517, 0.026815, 0.035371, 0.044980] #g 2 0 2
ordres = np.array([1, 2, 3, 4, 5])

K1 = ordres * g_norm1
K2 = ordres * g_norm2
X1 = K1 * np.sqrt(C)
X2 = K2 * np.sqrt(C2)
plt.figure(figsize=(8, 6))

plt.plot(X1, fwhm_1, 'o-', label='1st Serial (g=200)', color='blue', markersize=8)
plt.plot(X2, fwhm_2, 's-', label='2nd serial (g=202)', color='blue', markersize=8)

X3=np.concatenate((X1,X2),axis=0)
np.sort(X3)
fwhm_3 = np.concatenate((fwhm_1,fwhm_2),axis=0)
np.sort(fwhm_3)

# pente1, intersection1 = np.polyfit(X1, fwhm_1, 1)
# pente2, intersection2 = np.polyfit(X2, fwhm_2, 1)
# plt.plot(X1, pente1*X1 + intersection1, '--', color='blue', alpha=0.5)
# plt.plot(X2, pente2*X2 + intersection2, '--', color='blue', alpha=0.5)

pente3, intersection3 = np.polyfit(X3, fwhm_3, 1)
plt.plot(X3, pente3*X3 + intersection3, '--', color='blue', alpha=0.5)

plt.xlabel('$K\sqrt{C}$ (nm$^{-1}$)', fontsize=12)
plt.ylabel('FWHM $\Delta q$ (nm$^{-1}$)', fontsize=12)
plt.title('Modified Williamson-Hall Plot')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

plt.show()

# print(f"La pente de la série 1 est : {pente1:.4f}")
# print(f"La pente de la série 2 est : {pente2:.4f}")
print(f"La pente de la série est : {pente3:.7f}")

E=pente3**2*mu/(1-nu)
print(f"l'énergie obtenue par LPA est de :{E}")