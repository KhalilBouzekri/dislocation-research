import numpy as np

from . import fields

pi = np.pi
MU = 2.6e10  # shear modulus [Pa]


def edge_energy_density(e11, e22, e12, mu, nu):
    """w = 1/2 sigma:epsilon for in-plane strains (plane strain)."""
    lam = 2 * mu * nu / (1 - 2 * nu)
    return mu * (e11 * e11 + e22 * e22 + 2 * e12 * e12) + 0.5 * lam * (e11 + e22) ** 2


def screw_energy_density(e13, e23, mu):
    """w = 1/2 sigma:epsilon for anti-plane strains (e13 = e31, e23 = e32 both counted)."""
    return 2 * mu * (e13 * e13 + e23 * e23)


def mc_points(cfg, n_mc, seed_offset):
    rng = np.random.default_rng(seed_offset + cfg.index)
    x = rng.uniform(0, cfg.side, n_mc)
    y = rng.uniform(0, cfg.side, n_mc)
    return x, y


def core_mask(x, y, cfg, r0):
    """False for points closer than r0 (torus distance) to any dislocation."""
    L = cfg.side
    mask = np.ones(len(x), bool)
    for xd, yd in zip(cfg.x, cfg.y):
        dx = np.abs(x - xd)
        dx = np.minimum(dx, L - dx)
        dy = np.abs(y - yd)
        dy = np.minimum(dy, L - dy)
        mask &= dx * dx + dy * dy >= r0 * r0
    return mask


def _ring(order):
    if order == 0:
        return [(0, 0)]
    return [(n, m) for n in range(-order, order + 1) for m in range(-order, order + 1)
            if max(abs(n), abs(m)) == order]


class _Field:
    def __init__(self, n):
        self.e = np.zeros((5, n))

    def add(self, comps, sign, slot):
        for k, c in zip(slot, comps):
            self.e[k] += (sign * c).sum(0)

    def energy(self, mu, nu, mask):
        e11, e22, e12, e13, e23 = self.e
        w = edge_energy_density(e11, e22, e12, mu, nu) + screw_energy_density(e13, e23, mu)
        return float(np.where(mask, w, 0.0).mean())


def stored_energy(cfg, n_mc=50_000, seed_offset=1000, r0_factor=2.7,
                  pbc_orders=(0, 1, 2), ana_orders=(0, 1, 2), mu=MU,
                  edge_wall=None, chunk=64):
    """Stored elastic energy density E_s [J/m^3] of one configuration.

    PBC_n : isolated-dislocation fields summed over the (2n+1)^2 periodic cells.
    ANA_xn: wall formulas (exact periodicity along y), images x = -n..n along x.
    All methods use the same Monte-Carlo points and the same core cut-off r0 = r0_factor * b,
    so their differences are paired. Strains are dimensionless, hence E_s is in the unit of mu.
    """
    edge_wall = edge_wall or fields.edge_wall_strain
    nu, D, be, bs = cfg.nu, cfg.side, cfg.be, cfg.bs
    x, y = mc_points(cfg, n_mc, seed_offset)
    mask = core_mask(x, y, cfg, r0_factor * cfg.b)
    out = {}

    def accumulate(field, offsets, wall):
        for n_, m_ in offsets:
            for c0 in range(0, cfg.n, chunk):
                sl = slice(c0, c0 + chunk)
                s = cfg.sign[sl][:, None]
                dx = x[None, :] - (cfg.x[sl] + n_ * D)[:, None]
                dy = y[None, :] - (cfg.y[sl] + m_ * D)[:, None]
                if wall:
                    if be:
                        field.add(edge_wall(dx, dy, D, mu, nu, be), s, (0, 1, 2))
                    if bs:
                        field.add(fields.screw_wall_strain(dx, dy, D, bs), s, (3, 4))
                else:
                    if be:
                        field.add(fields.edge_strain(dx, dy, nu, be), s, (0, 1, 2))
                    if bs:
                        field.add(fields.screw_strain(dx, dy, bs), s, (3, 4))

    field = _Field(n_mc)
    for order in range(max(pbc_orders, default=-1) + 1):
        accumulate(field, _ring(order), wall=False)
        if order in pbc_orders:
            out[f"PBC_{order}"] = field.energy(mu, nu, mask)

    field = _Field(n_mc)
    for order in range(max(ana_orders, default=-1) + 1):
        offsets = [(0, 0)] if order == 0 else [(-order, 0), (order, 0)]
        accumulate(field, offsets, wall=True)
        if order in ana_orders:
            out[f"ANA_x{order}"] = field.energy(mu, nu, mask)
    return out


def energy_prefactor(cfg, mu=MU):
    """K b^2 rho / (4 pi) in J/m^3, with K = mu/(1-nu) (edge) or mu (screw)."""
    b = cfg.b * 1e-9
    K_edge = mu / (1 - cfg.nu)
    K = (K_edge * cfg.be ** 2 + mu * cfg.bs ** 2) / cfg.b ** 2
    return K * b * b * cfg.density / (4 * pi)


def theoretical_energy(cfg, Re, r0_factor=2.7, mu=MU):
    """E = K b^2 rho / (4 pi) ln(Re / r0), Re and r0 in nm."""
    return energy_prefactor(cfg, mu) * np.log(Re / (r0_factor * cfg.b))


def effective_outer_radius(Es, cfg, r0_factor=2.7, mu=MU):
    """Re such that the theoretical expression reproduces the measured E_s [nm]."""
    return r0_factor * cfg.b * np.exp(Es / energy_prefactor(cfg, mu))
