"""Second-order statistics of signed dislocation patterns (Illian et al. 2008, ch. 4).

Edge correction: minimum-image (torus) distances, consistent with periodic boundary conditions.
"""
import numpy as np

R_GRID = np.arange(2.0, 402.0, 2.0)  # nm
BANDWIDTH = 8.0  # Epanechnikov kernel half-width h [nm]


def torus_distances(P, Q, L, same):
    """Ordered-pair distances. For same=True each unordered pair i<j is returned once with weight 2."""
    d = np.abs(P[:, None, :] - Q[None, :, :])
    d = np.minimum(d, L - d)
    dist = np.hypot(d[..., 0], d[..., 1])
    if same:
        return dist[np.triu_indices(len(P), k=1)], 2
    return dist.ravel(), 1


def ripley_K(dist, weight, n_a, n_b, area, r=R_GRID):
    """K_ab(r) = A / (n_a n_b) * #{ordered pairs (i in a, j in b, i != j) : d_ij <= r}.

    n_b must be n_a - 1 for same-type pairs.
    """
    counts = (np.sort(dist)[None, :] <= r[:, None]).sum(1)
    return counts * weight * area / (n_a * n_b)


def pair_correlation(dist, weight, n_a, n_b, area, r=R_GRID, h=BANDWIDTH):
    """Kernel estimator g_ab(r) = A / (2 pi r n_a n_b) * sum_ij k_h(r - d_ij)."""
    u = (r[:, None] - dist[None, :]) / h
    k = np.where(np.abs(u) < 1, 0.75 / h * (1 - u * u), 0.0)
    return k.sum(1) * weight * area / (2 * np.pi * r * n_a * n_b)


def gaal_geszti(gpp, gmm, gpm):
    """Gaal & Geszti (1969) eqs. 6-7 for a homogeneous pattern with rho+ = rho-.

    Ga = (g++ + g--)/2 - g+-   (antisymmetric, enters the stored energy)
    Gs = (g++ + g--)/2 + g+-   (symmetric, geometry only)
    """
    return 0.5 * (gpp + gmm) - gpm, 0.5 * (gpp + gmm) + gpm


def signed_statistics(cfg, r=R_GRID, h=BANDWIDTH):
    P, M = cfg.positions(1), cfg.positions(-1)
    n_p, n_m, L, A = len(P), len(M), cfg.side, cfg.area
    out = {}
    for tag, (S, T, same, na, nb) in {
        "pp": (P, P, True, n_p, n_p - 1),
        "pm": (P, M, False, n_p, n_m),
        "mm": (M, M, True, n_m, n_m - 1),
    }.items():
        d, w = torus_distances(S, T, L, same)
        out["K" + tag] = ripley_K(d, w, na, nb, A, r)
        out["g" + tag] = pair_correlation(d, w, na, nb, A, r, h)
    out["Ga"], out["Gs"] = gaal_geszti(out["gpp"], out["gmm"], out["gpm"])
    return out


def dataset_statistics(cfgs, r=R_GRID, h=BANDWIDTH):
    """Mean (and standard deviation) over configurations of all signed statistics."""
    per_file = [signed_statistics(c, r, h) for c in cfgs]
    keys = per_file[0].keys()
    mean = {k: np.mean([p[k] for p in per_file], axis=0) for k in keys}
    std = {k: np.std([p[k] for p in per_file], axis=0) for k in keys}
    mean["r"] = r
    return mean, std


def dipole_lengths(cfg):
    """Torus distance between consecutive rows (2k, 2k+1), i.e. the two members of each dipole."""
    P = np.column_stack([cfg.x, cfg.y])
    d = np.abs(P[0::2] - P[1::2])
    d = np.minimum(d, cfg.side - d)
    return np.hypot(d[:, 0], d[:, 1])
