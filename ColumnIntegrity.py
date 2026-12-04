"""
Integrity of reinforced concrete column exposed to fire
-------------------------------------------------
Based on:

Van Coile, R., Hopkin, D., Elhami-Khorasani, N., & Gernay, T. (2021).
Demonstrating adequate safety for a concrete column exposed to fire, using
probabilistic methods. Fire and Materials, 45(7), 918-928.
https://doi.org/10.1002/fam.2835

  thermal    : 2D finite-difference conduction, EN 1992-1-2 concrete properties
  mechanical : fibre section + pinned-pinned column with 2nd-order effects
               (sinusoidal deflected shape; replaces the paper's SAFIR model)
  reliability: method 1 (Latin hypercube + Eq. 6), method 2 (listed fragility
               curve + FORM), method 3 (global safety factor, Eqs. 9-18)
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, qmc

SIGMA_SB = 5.67e-8          # Stefan-Boltzmann [W/m2K4]
EULER_GAMMA = 0.5772156649

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
@dataclass
class ColumnParams:
    """Defaults are the paper's ground-floor column (Section 3.2, Tables 1-2)."""
    b: float = 500.0            # square section side [mm]
    L: float = 4.0              # buckling length, pinned-pinned [m]
    n_bars: int = 12            # longitudinal bars, evenly spaced round the faces
    bar_dia: float = 20.0       # [mm]
    cover: float = 42.0         # clear cover to the longitudinal bar [mm]
    fck: float = 30.0           # [MPa]
    fyk: float = 500.0          # [MPa]
    fc_mean: float = 42.9
    fc_sd: float = 6.4
    fy_mean: float = 560.0
    fy_sd: float = 30.0
    e_sd: float = 0.004         # average eccentricity [m]
    f_sd: float = 0.004         # out of straightness [m]
    phi_sd: float = 0.0015      # out of plumbness [rad]
    PGk: float = 2000.0         # characteristic permanent load [kN]
    PQk: float = 1333.0         # characteristic imposed load [kN]
    KE_sd: float = 0.10         # load model uncertainty (mean 1)
    KR_sd: float = 0.15         # resistance model uncertainty (mean 1)
    moisture: float = 2.0       # [% of mass], 0 to 3
    rho: float = 2300.0         # concrete density at 20 C [kg/m3]
    Ps_target: float = 0.995    # target reliability given fire
    n_samples: int = 10000      # Latin hypercube realisations
    seed: int = 1

    def validate(self):
        if self.n_bars < 4 or self.n_bars % 4:
            raise ValueError("Number of bars must be a multiple of 4 (>= 4).")
        if not 0 < self.cover + self.bar_dia / 2 < self.b / 2:
            raise ValueError("Cover and bar diameter do not fit in the section.")
        if min(self.b, self.L, self.bar_dia, self.fc_mean, self.fy_mean,
               self.PGk, self.rho) <= 0 or self.PQk < 0:
            raise ValueError("Section, material and load values must be positive.")
        if not 0.5 < self.Ps_target < 1.0:
            raise ValueError("Target reliability must be between 0.5 and 1.")
        if not 0.0 <= self.moisture <= 3.0:
            raise ValueError("Moisture content must be between 0 and 3 %.")

# ---------------------------------------------------------------------------
# EN 1992-1-2 material data
# ---------------------------------------------------------------------------
_TC = np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200.])
# siliceous concrete, Table 3.1
_KC = np.array([1, 1, .95, .85, .75, .60, .45, .30, .15, .08, .04, .01, 0])
_EC1 = np.array([25, 40, 55, 70, 100, 150, 250, 250, 250, 250, 250, 250, 250]) * 1e-4
_ECU = np.array([200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450, 475, 500]) * 1e-4
# hot-rolled reinforcing steel, Table 3.2a
_KY = np.array([1, 1, 1, 1, 1, .78, .47, .23, .11, .06, .04, .02, 0])
_KP = np.array([1, 1, .81, .61, .42, .36, .18, .07, .05, .04, .02, .01, 0])
_KES = np.array([1, 1, .90, .80, .70, .60, .31, .13, .09, .07, .04, .02, 0])
ES20 = 200000.0  # [MPa]


def concrete_conductivity(T):
    """Mean of the EN 1992-1-2 upper and lower limits [W/mK]."""
    x = T / 100.0
    upper = 2.0 - 0.2451 * x + 0.0107 * x * x
    lower = 1.36 - 0.136 * x + 0.0057 * x * x
    return 0.5 * (upper + lower)


def concrete_cp(T, T_max, moisture):
    """Specific heat [J/kgK].  The moisture peak is not re-applied on cooling or
    re-heating once a cell has already been dried (T_max > 200 C)."""
    dry = np.interp(T, [20, 100, 200, 400, 1200], [900, 900, 1000, 1100, 1100])
    peak = float(np.interp(moisture, [0.0, 1.5, 3.0], [900, 1470, 2020]))
    if moisture <= 0:
        return dry
    wet = np.interp(T, [100, 100.001, 115, 200], [900, peak, peak, 1000])
    use_wet = (T > 100) & (T < 200) & (T_max < 200) & (T >= T_max - 0.5)
    return np.where(use_wet, wet, dry)


def concrete_density(T, rho):
    return rho * np.interp(T, [20, 115, 200, 400, 1200], [1, 1, .98, .95, .88])


def thermal_strain_concrete(T):
    return np.where(T <= 700, -1.8e-4 + 9e-6 * T + 2.3e-11 * T ** 3, 14e-3)


def thermal_strain_steel(T):
    return np.where(
        T <= 750, -2.416e-4 + 1.2e-5 * T + 0.4e-8 * T * T,
        np.where(T <= 860, 11e-3, -6.2e-3 + 2e-5 * T))


def concrete_retention(T, T_max):
    """Strength factor including no recovery on cooling.  Residual strength
    tends to 0.9 kc(T_max), after EN 1994-1-2 Annex C (simplified)."""
    k_peak = np.interp(T_max, _TC, _KC)
    cooled = np.where(T_max > 100,
                      np.clip((T_max - T) / np.maximum(T_max - 20, 1), 0, 1), 0)
    return k_peak * (1.0 - 0.1 * cooled)


def steel_retention_logistic(T, eps):
    """Probabilistic yield retention factor k_fy (Elhami Khorasani et al. 2015,
    2 % strain model).  eps is a standard normal variable."""
    T = float(T)
    k_ec = float(np.interp(T, _TC, _KY))
    k_hat = (k_ec + 1e-6) / 1.7
    x = (math.log(k_hat / (1 - k_hat)) + 0.412 - 0.81e-3 * T
         + 0.58e-6 * T ** 1.9 + 0.43 * np.asarray(eps, float))
    return 1.7 / (1.0 + np.exp(-x))


def steel_retention_mean(T):
    nodes, weights = np.polynomial.hermite_e.hermegauss(40)
    return float(np.sum(weights * steel_retention_logistic(T, nodes)) / weights.sum())

# ---------------------------------------------------------------------------
# Step 5: thermal response
# ---------------------------------------------------------------------------
def heat_sections(gas, t_gas, cp: ColumnParams, snap_times, h_conv=25.0,
                  emissivity=0.7, dx_mm=10.0):
    """2D conduction in a quarter of the square section, heated on all 4 faces.

    gas        : (n_columns, n_t) gas temperatures at times t_gas [s]
    snap_times : times [s] at which the temperature field is wanted
    Returns (T, T_max), each (n_snap, n_columns, n, n); index [iy, ix] runs
    from the section centre (0) to the face (n-1).
    """
    gas = np.atleast_2d(np.asarray(gas, float))
    snap_times = np.asarray(snap_times, float)
    ncol = gas.shape[0]
    n = max(5, int(round(cp.b / 2 / dx_mm)))
    dx = cp.b / 2000.0 / n
    dt_max = min(5.0, 0.2 * cp.rho * 880 * dx * dx / 1.7)

    T = np.full((ncol, n, n), 20.0)
    Tm = T.copy()
    Ts_x = np.full((ncol, n), 20.0)   # surface temperature, face x = +b/2
    Ts_y = np.full((ncol, n), 20.0)
    out = np.empty((len(snap_times), ncol, n, n))
    out_max = np.empty_like(out)

    def face_flux(Tc, Ts, Tg, lam):
        G = lam / (dx / 2)
        for _ in range(3):
            a, b_ = Tg + 273.15, Ts + 273.15
            h = h_conv + emissivity * SIGMA_SB * (a * a + b_ * b_) * (a + b_)
            Ts = (G * Tc + h * Tg) / (G + h)
        return G * (Ts - Tc), Ts     # [W/m2] into the cell

    t = 0.0
    for k, ts in enumerate(snap_times):
        while t < ts - 1e-9:
            dt = min(dt_max, ts - t)
            Tg = np.array([np.interp(t + dt / 2, t_gas, g) for g in gas])[:, None]
            lam = concrete_conductivity(T)
            net = np.zeros_like(T)          # [W/m2] x face area / dx later
            fx = 0.5 * (lam[:, :, 1:] + lam[:, :, :-1]) * (T[:, :, 1:] - T[:, :, :-1]) / dx
            net[:, :, :-1] += fx
            net[:, :, 1:] -= fx
            fy = 0.5 * (lam[:, 1:, :] + lam[:, :-1, :]) * (T[:, 1:, :] - T[:, :-1, :]) / dx
            net[:, :-1, :] += fy
            net[:, 1:, :] -= fy
            q, Ts_x = face_flux(T[:, :, -1], Ts_x, Tg, lam[:, :, -1])
            net[:, :, -1] += q
            q, Ts_y = face_flux(T[:, -1, :], Ts_y, Tg, lam[:, -1, :])
            net[:, -1, :] += q
            C = concrete_density(T, cp.rho) * concrete_cp(T, Tm, cp.moisture)
            T = T + dt * net / (C * dx)
            np.maximum(Tm, T, out=Tm)
            t += dt
        out[k], out_max[k] = T, Tm
    return out, out_max


# ---------------------------------------------------------------------------
# Step 6: mechanical response
# ---------------------------------------------------------------------------
def bar_positions(cp):
    """Bar centre coordinates [m] relative to the section centre."""
    a = cp.b / 2 - cp.cover - cp.bar_dia / 2          # [mm]
    per = cp.n_bars // 4
    s = np.linspace(-a, a, per + 1)
    pts = ([(v, -a) for v in s[:-1]] + [(a, v) for v in s[:-1]]
           + [(-v, a) for v in s[:-1]] + [(-a, -v) for v in s[:-1]])
    return np.array(pts) / 1000.0


def _steel_stress(eps, fy, fp, E):
    """EN 1992-1-2 elliptical stress-strain law (symmetric tension/compression)."""
    esy, est, esu = 0.02, 0.15, 0.20
    s = np.abs(eps)
    fp = np.minimum(fp, 0.999999 * fy)
    esp = fp / E
    d = fy - fp
    c = d * d / np.maximum((esy - esp) * E - 2 * d, 1e-9)
    a = np.sqrt((esy - esp) * (esy - esp + c / E))
    b = np.sqrt(c * (esy - esp) * E + c * c)
    curve = fp - c + (b / a) * np.sqrt(np.maximum(a * a - (esy - s) ** 2, 0))
    out = np.where(s <= esp, s * E, np.where(s <= esy, curve, fy))
    out = np.where(s > est, fy * np.clip(1 - (s - est) / (esu - est), 0, 1), out)
    return np.sign(eps) * out


class SectionState:
    """Axial force - moment tables of one heated section.

    Strains are compression positive: total strain = eps0 + kappa * y and
    mechanical strain = total strain + thermal strain.
    """
    EPS0 = np.linspace(-0.016, 0.034, 201)
    KAPPA = np.geomspace(2e-5, 0.10, 56)       # [1/m]
    N_FY = 33

    def __init__(self, T, T_max, cp: ColumnParams):
        self.cp = cp
        n = T.shape[0]
        half = cp.b / 2000.0
        dx = half / n
        centres = (np.arange(n) + 0.5) * dx

        # --- concrete: per unit fc20, so N_c scales linearly with the sample
        full_T = np.vstack([T[::-1], T])        # 2n layers over the height, n across
        full_M = np.vstack([T_max[::-1], T_max])
        y = np.r_[-centres[::-1], centres]
        kc = concrete_retention(full_T, full_M)
        ec1 = np.interp(full_M, _TC, _EC1)
        ecu = np.interp(full_M, _TC, _ECU)
        eth = thermal_strain_concrete(full_T)
        grid = np.linspace(-0.03, 0.055, 1701)   # total-strain grid per layer
        em = grid[None, None, :] + eth[:, :, None]
        e1, eu = ec1[:, :, None], ecu[:, :, None]
        ep = np.clip(em, 0, None)
        rise = 3 * ep / (e1 * (2 + (ep / e1) ** 3))
        fall = np.clip((eu - ep) / (eu - e1), 0, 1)
        layer = (np.where(ep <= e1, rise, fall) * kc[:, :, None]).sum(axis=1)
        layer *= 2 * dx * dx * 1000.0           # both halves; MPa*m2 -> kN

        strain = self.EPS0[None, :, None] + self.KAPPA[:, None, None] * y[None, None, :]
        self.Nc = np.zeros(strain.shape[:2])
        self.Mc = np.zeros_like(self.Nc)
        for j, yj in enumerate(y):
            F = np.interp(strain[:, :, j], grid, layer[j])
            self.Nc += F
            self.Mc += F * yj

        # --- reinforcement: group bars with identical temperature
        bars = bar_positions(cp)
        ax = np.abs(bars)
        coords = np.r_[0.0, centres, half]

        def at(field, px, py):
            f = np.pad(field, 1, mode="edge")
            row = np.array([np.interp(px, coords, f[i]) for i in range(n + 2)])
            return float(np.interp(py, coords, row))

        groups = {}
        for (px, py), (qx, qy) in zip(ax, bars):
            Tb = at(T, px, py)
            Tbm = at(T_max, px, py)
            key = (round(Tb, 3), round(Tbm, 3))
            groups.setdefault(key, []).append(qy)
        area = math.pi * (cp.bar_dia / 2000.0) ** 2
        self.groups = []
        for (Tb, _), ys in groups.items():
            self.groups.append((Tb, np.array(ys), area))
        self.bar_T = max(g[0] for g in self.groups)

    def _steel_tables(self, Tb, ys, area, fy_T):
        """N, M of one temperature group for each hot yield strength in fy_T."""
        ky = max(float(np.interp(Tb, _TC, _KY)), 1e-4)
        ratio = float(np.interp(Tb, _TC, _KP)) / ky
        E = max(float(np.interp(Tb, _TC, _KES)), 1e-4) * ES20
        eth = float(thermal_strain_steel(Tb))
        N = np.zeros((len(fy_T),) + self.Nc.shape)
        M = np.zeros_like(N)
        fy = fy_T[:, None, None]
        for yv in np.unique(np.round(ys, 9)):
            count = np.sum(np.isclose(ys, yv))
            strain = self.EPS0[None, :] + self.KAPPA[:, None] * yv + eth
            F = _steel_stress(strain[None], fy, ratio * fy, E) * area * count * 1000.0
            N += F
            M += F * yv
        return N, M

    def capacity(self, fc, fy20, kfy_eps, e0, return_delta=False, deterministic=False):
        """Maximum axial load P_max,num [kN] for arrays of realisations.

        fc, fy20 [MPa]; kfy_eps standard normal variable of k_fy; e0 total
        mid-height imperfection [m].  With deterministic=True the mean value of
        k_fy is used instead of a sample.
        """
        fc, fy20, kfy_eps, e0 = np.broadcast_arrays(
            *[np.atleast_1d(np.asarray(v, float)) for v in (fc, fy20, kfy_eps, e0)])
        ns = len(fc)
        e0 = np.maximum(np.abs(e0), 1e-5)

        tables = []
        for Tb, ys, area in self.groups:
            if deterministic:
                fy_T = fy20 * steel_retention_mean(Tb)
            else:
                fy_T = fy20 * steel_retention_logistic(Tb, kfy_eps)
            fy_T = np.maximum(fy_T, 1e-3)
            lo, hi = fy_T.min(), fy_T.max()
            nodes = (np.array([lo]) if hi - lo < 1e-9
                     else np.linspace(lo, hi, self.N_FY))
            Ns, Ms = self._steel_tables(Tb, ys, area, nodes)
            tables.append((fy_T, nodes, Ns.astype(np.float32), Ms.astype(np.float32)))

        arm = self.cp.L ** 2 / math.pi ** 2      # delta = kappa * L^2 / pi^2
        best = np.zeros(ns)
        delta = np.zeros(ns)
        Nc, Mc = self.Nc.astype(np.float32), self.Mc.astype(np.float32)
        kappa32 = self.KAPPA.astype(np.float32)
        for i0 in range(0, ns, 32):
            sl = slice(i0, min(i0 + 32, ns))
            m = sl.stop - sl.start
            f32 = fc[sl].astype(np.float32)[:, None, None]
            N = f32 * Nc
            M = f32 * Mc
            for fy_T, nodes, Ns, Ms in tables:
                if len(nodes) == 1:
                    N += Ns[0]
                    M += Ms[0]
                else:
                    pos = (fy_T[sl] - nodes[0]) / (nodes[1] - nodes[0])
                    j = np.clip(pos.astype(int), 0, len(nodes) - 2)
                    w = (pos - j).astype(np.float32)[:, None, None]
                    for total, tab in ((N, Ns), (M, Ms)):
                        low = tab[j]
                        high = tab[j + 1]
                        high -= low
                        high *= w
                        total += low
                        total += high
            ecc = e0[sl].astype(np.float32)[:, None] + kappa32[None, :] * np.float32(arm)
            g = M - N * ecc[:, :, None]          # internal - external moment
            g0, g1 = g[:, :, :-1], g[:, :, 1:]
            cross = (g0 > 0) != (g1 > 0)
            den = np.where(cross, g0 - g1, 1.0)
            w = np.where(cross, g0 / den, 0.0)
            P = np.where(cross, N[:, :, :-1] + w * (N[:, :, 1:] - N[:, :, :-1]), 0.0)
            per_kappa = P.max(axis=2)
            k_best = per_kappa.argmax(axis=1)
            best[sl] = per_kappa[np.arange(m), k_best]
            delta[sl] = self.KAPPA[k_best] * arm
        if return_delta:
            return best, delta
        return best

    def mean_capacity(self):
        """Capacity with every input at its mean (zero-mean imperfections are
        represented by one standard deviation of the combined imperfection)."""
        cp = self.cp
        return float(self.capacity(cp.fc_mean, cp.fy_mean, 0.0, nominal_imperfection(cp),
                                   deterministic=True)[0])


def nominal_imperfection(cp):
    return math.sqrt(cp.e_sd ** 2 + cp.f_sd ** 2 + (cp.phi_sd * cp.L / 2) ** 2)


def mid_height_deflection(state, P):
    """Smallest equilibrium deflection under load P with mean inputs [m], or
    None if the column cannot carry P."""
    cp = state.cp
    N = cp.fc_mean * state.Nc
    M = cp.fc_mean * state.Mc
    for Tb, ys, area in state.groups:
        fy = np.array([cp.fy_mean * steel_retention_mean(Tb)])
        Ns, Ms = state._steel_tables(Tb, ys, area, fy)
        N = N + Ns[0]
        M = M + Ms[0]
    arm = cp.L ** 2 / math.pi ** 2
    prev = None
    for k, kappa in enumerate(state.KAPPA):
        above = np.nonzero(N[k] >= P)[0]
        if not len(above) or above[0] == 0:
            return None
        j = above[0]
        w = (P - N[k, j - 1]) / (N[k, j] - N[k, j - 1])
        Mint = M[k, j - 1] + w * (M[k, j] - M[k, j - 1])
        g = Mint - P * (nominal_imperfection(cp) + kappa * arm)
        if g >= 0:
            d = kappa * arm
            if prev is not None:
                d0, g0 = prev
                d = d0 + (d - d0) * (-g0) / (g - g0)
            return float(d)
        prev = (kappa * arm, g)
    return None


# ---------------------------------------------------------------------------
# Step 7: reliability
# ---------------------------------------------------------------------------
def lognormal_params(mean, sd):
    s2 = math.log(1.0 + (sd / mean) ** 2)                 # Eq. (14)
    return math.log(mean) - 0.5 * s2, math.sqrt(s2)


def sample_inputs(cp):
    """Latin hypercube samples of the Table 1 variables."""
    u = qmc.LatinHypercube(d=6, seed=cp.seed).random(cp.n_samples)
    z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
    mu, s = lognormal_params(cp.fc_mean, cp.fc_sd)
    fc = np.exp(mu + s * z[:, 0])
    mu, s = lognormal_params(cp.fy_mean, cp.fy_sd)
    fy = np.exp(mu + s * z[:, 1])
    kfy_eps = z[:, 2]
    # equivalent mid-height imperfection (all three taken in the same plane)
    e0 = cp.e_sd * z[:, 3] + cp.f_sd * z[:, 4] + cp.phi_sd * z[:, 5] * cp.L / 2
    return fc, fy, kfy_eps, np.abs(e0)


def load_stats(cp):
    """Mean and standard deviation of P_E = K_E (P_G + P_Q), Eqs. (3)-(4)."""
    muG, sG = cp.PGk, 0.1 * cp.PGk
    muQ, sQ = 0.2 * cp.PQk, 0.22 * cp.PQk
    mean = muG + muQ
    sd = math.sqrt(cp.KE_sd ** 2 * mean ** 2 + sG ** 2 + sQ ** 2)
    return mean, sd


def failure_prob_lognormal(muR, VR, muE, VE):
    """Eq. (6): P[R < E] for two independent lognormal variables."""
    num = math.log(muE / muR * math.sqrt((VR ** 2 + 1) / (VE ** 2 + 1)))
    den = math.sqrt(math.log((VR ** 2 + 1) * (VE ** 2 + 1)))
    return float(norm.cdf(num / den))


def method1(P_num, cp):
    """Direct probability calculation from samples of P_max,num (Table 3, Eq. 6)."""
    mean = float(np.mean(P_num))
    sd = float(np.std(P_num, ddof=1))
    V_num = sd / mean
    V_R = math.sqrt((1 + V_num ** 2) * (1 + cp.KR_sd ** 2) - 1)   # Eq. (5)
    muE, sE = load_stats(cp)
    Pf = failure_prob_lognormal(mean, V_R, muE, sE / muE) if mean > 0 else 1.0
    return {"mean_num": mean, "sd_num": sd, "V_num": V_num, "mean_R": mean,
            "V_R": V_R, "Pf": Pf, "beta": float(-norm.ppf(Pf)),
            "ok": Pf <= 1 - cp.Ps_target}


def form(cp, mean_R, V_R, tol=1e-8):
    """Method 2: FORM (HL-RF) on Z = P_max - K_E (P_G + P_Q), Eq. (7), Table 4."""
    muR, sR = lognormal_params(mean_R, V_R * mean_R)
    muK, sK = lognormal_params(1.0, cp.KE_sd)
    muG, sG = cp.PGk, 0.1 * cp.PGk
    scale = max(0.22 * cp.PQk, 1e-9) * math.sqrt(6) / math.pi
    loc = 0.2 * cp.PQk - EULER_GAMMA * scale

    def g(u):
        R = math.exp(muR + sR * u[0])
        KE = math.exp(muK + sK * u[1])
        G = muG + sG * u[2]
        Q = loc - scale * math.log(-norm.logcdf(u[3]))
        return (R - KE * (G + Q)) / cp.PGk

    u = np.zeros(4)
    for _ in range(200):
        g0 = g(u)
        grad = np.array([(g(u + h) - g(u - h)) / 2e-5 for h in np.eye(4) * 1e-5])
        new = (grad @ u - g0) / (grad @ grad) * grad
        step = new - u
        u = u + 0.5 * step
        if np.linalg.norm(step) < tol:
            break
    beta = float(np.linalg.norm(u) * (1 if g(np.zeros(4)) > 0 else -1))
    Pf = float(norm.cdf(-beta))
    return {"beta": beta, "Pf": Pf, "ok": Pf <= 1 - cp.Ps_target}


def method3(cp, V_Rnum=0.15, mu_E=None, V_E=None):
    """Global safety factor, Eqs. (9)-(18).

    E = P_E / K_R.  With mu_E=None the exact mean of E is used, which includes
    E[1/K_R] = 1 + V_KR^2.  The paper uses mean(P_E) in Eq. (18)."""
    beta_t = float(norm.ppf(cp.Ps_target))
    muPE, sPE = load_stats(cp)
    V_PE = sPE / muPE
    V_KR = cp.KR_sd
    if V_E is None:
        V_E = math.sqrt((1 + V_PE ** 2) * (1 + V_KR ** 2) - 1)
    if mu_E is None:
        mu_E = muPE * (1 + V_KR ** 2)
    sR = math.sqrt(math.log(1 + V_Rnum ** 2))
    sE = math.sqrt(math.log(1 + V_E ** 2))
    gR = math.exp(0.8 * beta_t * sR + 0.5 * sR ** 2)       # Eq. (16)
    gE = math.exp(0.7 * beta_t * sE - 0.5 * sE ** 2)       # Eq. (17)
    return {"beta_t": beta_t, "gamma_R": gR, "gamma_E": gE, "gamma_0": gR * gE,
            "V_E": V_E, "mu_E": mu_E, "P_required": gR * gE * mu_E}


def monte_carlo_check(P_num, cp, n=2_000_000):
    """Brute-force failure probability, without lognormal fits."""
    rng = np.random.default_rng(cp.seed + 7)
    R = rng.choice(P_num, n)
    mu, s = lognormal_params(1.0, cp.KR_sd)
    R = R * np.exp(rng.normal(mu, s, n))
    mu, s = lognormal_params(1.0, cp.KE_sd)
    KE = np.exp(rng.normal(mu, s, n))
    G = rng.normal(cp.PGk, 0.1 * cp.PGk, n)
    scale = 0.22 * cp.PQk * math.sqrt(6) / math.pi
    Q = rng.gumbel(0.2 * cp.PQk - EULER_GAMMA * scale, scale, n)
    return float(np.mean(R < KE * (G + Q)))


def assess_state(state, samples, cp):
    """Run all three assessment methods on one heated section."""
    P_num = state.capacity(*samples)
    m1 = method1(P_num, cp)
    m2 = form(cp, m1["mean_R"], m1["V_R"])
    m3 = method3(cp, V_Rnum=max(m1["V_num"], 1e-3))
    m3["P_mean"] = state.mean_capacity()
    m3["ok"] = m3["P_mean"] >= m3["P_required"]
    return {"P_num": P_num, "m1": m1, "m2": m2, "m3": m3}


# ---------------------------------------------------------------------------
# Complete analyses
# ---------------------------------------------------------------------------
def travelling_assessment(gas, t_gas, cp, h_conv=35.0, cooling_min=240.0,
                          step_min=10.0, progress=None):
    """Assess columns exposed to individual gas temperature histories.

    gas : (n_columns, n_t) ceiling gas temperature at each column [C].
    The gas is ambient after the end of t_gas while the sections keep being
    analysed for cooling_min, because the interior goes on heating.

    For each column the mean-value capacity is tracked every step_min; the full
    probabilistic assessment is made at the instant of lowest mean capacity.
    """
    cp.validate()
    gas = np.atleast_2d(gas)
    t_gas = np.asarray(t_gas, float)
    dt = t_gas[1] - t_gas[0]
    tail = t_gas[-1] + np.arange(dt, cooling_min * 60 + dt, dt)
    t_all = np.r_[t_gas, tail]
    gas_all = np.hstack([gas, np.full((len(gas), len(tail)), 20.0)])
    times = np.arange(0.0, t_all[-1] + 1e-9, step_min * 60)

    # identical exposures (e.g. columns on the same line) are solved once
    unique, inverse = np.unique(np.round(gas_all, 1), axis=0, return_inverse=True)
    inverse = np.ravel(inverse)
    T, Tm = heat_sections(unique, t_all, cp, times, h_conv=h_conv)
    samples = sample_inputs(cp)

    solved = []
    for u in range(len(unique)):
        if progress:
            progress(u, len(unique))
        states = [SectionState(T[k, u], Tm[k, u], cp) for k in range(len(times))]
        P_mean = np.array([s.mean_capacity() for s in states])
        k0 = int(P_mean.argmin())
        k_crit = k0
        crit = assess_state(states[k0], samples, cp)
        solved.append({
            "times": times, "P_mean": P_mean,
            "gas_max": float(unique[u].max()),
            "bar_T_max": float(max(s.bar_T for s in states)),
            "t_crit": float(times[k_crit]),
            "end_is_critical": bool(k_crit == len(times) - 1
                                    and P_mean[-1 - int(60 / step_min)] > 1.01 * P_mean[-1]),
            "state": states[k_crit], **crit,
        })
    return [solved[i] for i in inverse]
