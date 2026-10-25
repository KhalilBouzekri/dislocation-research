"""Formulas exactly as implemented in the earlier code, kept to reproduce and explain its errors."""
import numpy as np

pi = np.pi


def edge_wall_strain_old(dx, dy, D, mu, nu, be):
    """epsilon11, epsilon22, epsilon12 of the original Dislocations.py (lines 260-310)."""
    X = dx / D
    Y = dy / D
    ch = np.cosh(2 * pi * X)
    c = np.cos(2 * pi * Y)
    sh = np.sinh(2 * pi * X)
    sn = np.sin(2 * pi * Y)
    den = ch - c
    e11 = be * (-pi * sn) / den - 2 * X * pi ** 2 * (sh * sn) / den ** 2
    e11 = e11 / (4 * pi * (1 - nu) * D)
    e11 = e11 + (be * nu / (4 * pi * (1 - nu) * D)) * (2 * nu * pi * sn) / den
    e22 = be * (-pi * sn) / den + 2 * X * pi ** 2 * (sh * sn) / den ** 2
    e22 = e22 / (4 * pi * (1 - nu) * D)
    e22 = e22 + (-be * nu / (4 * pi * (1 - nu) * D)) * (pi * sn) / den
    e12 = 2 * pi ** 2 * X * (ch * c - 1) / den ** 2 * be / (4 * pi * (1 - nu) * D)
    return e11, e22, e12


def sigma11_document(dx, dy, D, mu, nu, be):
    """sigma11 as printed in the source note: prefactor mu*be/(2*pi*(1-nu)*D)."""
    X = dx / D
    Y = dy / D
    ch = np.cosh(2 * pi * X)
    c = np.cos(2 * pi * Y)
    sh = np.sinh(2 * pi * X)
    sn = np.sin(2 * pi * Y)
    den = ch - c
    return -mu * be / (2 * pi * (1 - nu) * D) * sn * (den + 2 * pi * X * sh) / den ** 2


def screw_energy_density_old(e13, e23, mu):
    """Screw energy density used in the first random-model report: misses the e31, e32 terms."""
    return mu * (e13 * e13 + e23 * e23)


def screw_energy_old_route(cfg, n_mc=50_000, seed_offset=2000, r0_factor=2.7, mu=2.6e10):
    """'Analytical' screw route of calc_random.py: isolated-screw fields with images along x only
    (no periodicity along y) and the incomplete energy density above."""
    from .energy import mc_points, core_mask
    from .fields import screw_strain

    x, y = mc_points(cfg, n_mc, seed_offset)
    mask = core_mask(x, y, cfg, r0_factor * cfg.b)
    e13 = np.zeros(n_mc)
    e23 = np.zeros(n_mc)
    for n_ in (-1, 0, 1):
        for s, xd, yd in zip(cfg.sign, cfg.x + n_ * cfg.side, cfg.y):
            a, b = screw_strain(x - xd, y - yd, cfg.bs)
            e13 += s * a
            e23 += s * b
    return float(np.where(mask, screw_energy_density_old(e13, e23, mu), 0.0).mean())


def pair_correlation_unweighted_same_sign(cfg, r, h):
    """g++ and g-- as in calc_corr.py: unordered pairs counted once but normalised by n(n-1)."""
    from .spatial import torus_distances, pair_correlation

    out = []
    for s in (1, -1):
        P = cfg.positions(s)
        d, _ = torus_distances(P, P, cfg.side, True)
        out.append(pair_correlation(d, 1, len(P), len(P) - 1, cfg.area, r, h))
    return tuple(out)
