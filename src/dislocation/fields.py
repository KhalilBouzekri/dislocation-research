"""Elastic fields of straight dislocations (isotropic elasticity, plane strain).

Convention: (dx, dy) = field point minus dislocation position, in nm.
Strains are dimensionless; b, D in nm; stresses in the unit of mu.
"""
import numpy as np

pi = np.pi


def edge_strain(dx, dy, nu, be):
    """Isolated edge dislocation (b along x, line along z)."""
    C = be / (4 * pi * (1 - nu))
    r2 = dx * dx + dy * dy
    r4 = r2 * r2
    df = dx * dx - dy * dy
    e11 = -C * dy * (2 * dx * dx + (1 - 2 * nu) * r2) / r4
    e22 = C * dy * (df + 2 * nu * r2) / r4
    e12 = C * dx * df / r4
    return e11, e22, e12


def edge_stress(dx, dy, mu, nu, be):
    """Isolated edge dislocation stresses (Hull & Bacon)."""
    K = mu * be / (2 * pi * (1 - nu))
    r4 = (dx * dx + dy * dy) ** 2
    s11 = -K * dy * (3 * dx * dx + dy * dy) / r4
    s22 = K * dy * (dx * dx - dy * dy) / r4
    s12 = K * dx * (dx * dx - dy * dy) / r4
    return s11, s22, s12


def screw_strain(dx, dy, bs):
    """Isolated screw dislocation (b along the line z)."""
    r2 = dx * dx + dy * dy
    C = bs / (4 * pi)
    return -C * dy / r2, C * dx / r2


def edge_wall_stress(dx, dy, D, mu, nu, be):
    """Wall of edge dislocations, period D along y (Aoufi; sigma11 prefactor corrected)."""
    X = dx / D
    Y = dy / D
    ch = np.cosh(2 * pi * X)
    c = np.cos(2 * pi * Y)
    sh = np.sinh(2 * pi * X)
    sn = np.sin(2 * pi * Y)
    den = ch - c
    s11 = -mu * be / (2 * (1 - nu) * D) * sn * (den + 2 * pi * X * sh) / den ** 2
    s22 = mu * be / (2 * pi * (1 - nu) * D) * (-pi * sn / den + 2 * X * pi ** 2 * sh * sn / den ** 2)
    s12 = mu * be / (2 * pi * (1 - nu) * D) * 2 * pi ** 2 * X * (ch * c - 1) / den ** 2
    return s11, s22, s12


def edge_wall_strain(dx, dy, D, mu, nu, be):
    """Wall strains obtained from the wall stresses through Hooke's law (plane strain)."""
    s11, s22, s12 = edge_wall_stress(dx, dy, D, mu, nu, be)
    e11 = ((1 - nu) * s11 - nu * s22) / (2 * mu)
    e22 = ((1 - nu) * s22 - nu * s11) / (2 * mu)
    e12 = s12 / (2 * mu)
    return e11, e22, e12


def screw_wall_strain(dx, dy, D, bs):
    """Wall of screw dislocations, period D along y."""
    X = dx / D
    Y = dy / D
    den = np.cosh(2 * pi * X) - np.cos(2 * pi * Y)
    e13 = -bs / (4 * D) * np.sin(2 * pi * Y) / den
    e23 = bs / (4 * D) * np.sinh(2 * pi * X) / den
    return e13, e23


def wall_by_image_sum(dx, dy, D, nu, be=0.0, bs=0.0, M=200_000, mu=1.0, stress=False):
    """Reference wall field: direct sum over the 2M+1 images y + mD of the isolated solution.

    Returns (e11, e22, e12, e13, e23), or the edge stresses when stress=True.
    """
    m = np.arange(-M, M + 1)
    ddy = dy - m * D
    if stress:
        return tuple(v.sum() for v in edge_stress(dx, ddy, mu, nu, be))
    out = [0.0, 0.0, 0.0, 0.0, 0.0]
    if be:
        out[:3] = [v.sum() for v in edge_strain(dx, ddy, nu, be)]
    if bs:
        out[3:] = [v.sum() for v in screw_strain(dx, ddy, bs)]
    return tuple(out)
