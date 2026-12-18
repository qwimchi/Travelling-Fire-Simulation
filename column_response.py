"""
Column Response Model
----------------------------------------------------------------------------
Based on paper: Jokinen, T., & Ranua, R. (2024). Calculation of fire protected steel section
temperatures in performance-based fire design - EC3 calculation method generalized for
non-uniform fire exposure. Structures in Fire (SiF 2024), Coimbra.

Models temperatures of fire protected steel columns under the non-uniform exposure of the
travelling fire in fire_sim.py.

A steel section is split into four identical "virtual" sections, each exposed on one side k, 
only to that side's adiabatic surface temperature theta_AST,k, and the partial temperature
changes are summed.

Use it as:  import column_response as cr

Equations from Paper
----------------------------------------------------------------------------
Fire protected steel section temperature at next time step:
  (4)  theta_a,t+1 = theta_a,t + d_theta_a ,
                     but theta_a,t+1 <= max(theta_a,unp,0 ... theta_a,unp,t)
Change in fire protected steel section temperature during time step: 
  (5)  d_theta_a,t = sum_{k=1}^n d_theta_a,t,k
Partial temperature change in fire protected steel section resulting from
adiabatic surface temperature acting on the corresponding side of the section:
  (6)  d_theta_a,t,k = [lambda_p,k (A_p,k / V) (theta_AST,k,t - theta_a,t) d_t]
                        / (d_p,eff c_a rho_a (1 + Phi_k / 3))
                        - (e^(Phi_k / 10) - 1) d_theta_AST,k,t
                        but d_theta_a,t,k >= 0 if d_theta_AST,k,t > 0
Heat capacity ratio on side k:
 (7)  Phi_k = (c_p,k rho_p,k d_p,eff A_p,k) / (c_a rho_a V)
Temperature of the fire protection material on each side of the section:
  (8)  theta_p,k,t = (theta_AST,k,t + theta_a,t) / 2

Column Properties
----------------------------------------------------------------------------
Insulation materials:
* Rock wool with density 170 kg/m3 (Fig. 2): lambda 0.037 -> 0.855 W/mK,
  c 880 -> 1580 J/kgK, rho 170 -> 151 kg/m3 over 0-1200 C.
* Intumescent paint (Fig. 3): lambda 0.30 -> 0.05 W/mK over 0-1200 C, c 1200 J/kgK,
  rho 100 kg/m3, used with a constant effective thickness d_p,eff.
* Constant: own constant values for lambda_p, rho_p, c_p.

Section factor, A_p / V = steel perimeter / steel cross-section area
Each column section is exposed on four plan faces of its h x b box 

For I/H beam steel section with contour protection:
* Face normal to h (outer flange face) = b
* Face normal to b (flange tips, inner flange faces and web face) = h + b - t_w
-> Perimeter of heat exposure A_p = 4b + 2h - 2t_w
For I/H beam with box/hollow protection:
* Face normal to h = b
* Face normal to b = h
-> Perimeter of heat exposure A_p = 2(b + h)
For SHS/RHS (square/rectangle hollow section) contour and box protection equivalent:
* Face normal to h = b
* Face normal to b = h
-> Perimeter of heat exposure A_p = 2(b + h)
                
For unprotected sections:
* I/H use b on flange faces and the box value h on the concave web sides (shadow effect)
* SHS/RHS use b, h

Assumptions
----------------------------------------------------------------------------
* AST per side assumed to be iTFM ceiling gas temperature averaged across full width of
  face so the face nearest the approaching fire heats first, the far face last, and a face
  lying along the path sees the fire front sweep across it. iTFM gives gas temperatures,
  not ASTs from a CFD model.
* 2D ceiling gas temperature is applied over the full column height.
* Faces against compartment walls are taken as obstructed (adiabatic). A face counts as
 "against a wall" when the outside of the protection reaches the compartment boundary.
* The "constant" default designs are indicative generic values, the paper ones are generic
  models; neither are specific to a particular product.
* After burn-out the gas immediately returns to ambient T_inf, steel history continues for
  a cooling tail of max(15 min, 10 % of the fire duration).
* Exact insulation thermal properites were not in paper, values read off Figure 2 and 3.
"""

import math
import numpy as np
from types import SimpleNamespace

import fire_sim as fs

# --------------------------------------------------------------------------
#  Fire protected steel model
# --------------------------------------------------------------------------

# Response parameters.
FACES = ("+x", "-x", "+y", "-y")
SHAPES = ("I/H section", "Square/rect. hollow")
PROTECTIONS = ("Contour (spray / paint)", "Box (board)")
MATERIALS = ("Constant (λ_p, ρ_p, c_p below)",
             "Rock wool 170 kg/m³",
             "Intumescent paint")
DESIGN_KEYS = ("shape", "h", "b", "tw", "tf", "A", "protection", "material",
               "dp", "lam_p", "rho_p", "c_p", "rho_a")

# Temperature dependent insulation properties of rock wool with 170 kg/m^3 density off Fig. 2.
_RW_T = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 600.0, 800.0, 1200.0])
_RW_LAM = np.array([0.037, 0.045, 0.088, 0.128, 0.168, 0.285, 0.440, 0.855])
_RW_CT = np.array([0.0, 50.0, 100.0, 200.0, 400.0, 1200.0])
_RW_C = np.array([880.0, 880.0, 1030.0, 1160.0, 1280.0, 1580.0])
_RW_RT = np.array([0.0, 100.0, 200.0, 800.0, 900.0, 1200.0])
_RW_RHO = np.array([170.0, 170.0, 167.0, 166.0, 163.0, 151.0])

# Temperature dependent insulation properties of intumescent paint with constant effective thickness off Fig 3.
_IP_T = np.array([0.0, 100.0, 150.0, 400.0, 1200.0])
_IP_LAM = np.array([0.30, 0.30, 0.10, 0.05, 0.05])
_IP_C, _IP_RHO = 1200.0, 100.0

# Insulation lambda, rho, c at the protection temperature theta_p interpolated for smooth curve.
def insulation_props(mat, theta_p, lam, rho, c):
    th = np.asarray(theta_p, float)
    mat = np.asarray(mat)[:, None]
    L = np.broadcast_to(np.asarray(lam, float)[:, None], th.shape).copy()
    R = np.broadcast_to(np.asarray(rho, float)[:, None], th.shape).copy()
    C = np.broadcast_to(np.asarray(c, float)[:, None], th.shape).copy()
    rw, ip = np.broadcast_to(mat == 1, th.shape), np.broadcast_to(mat == 2, th.shape)
    if rw.any():
        L[rw] = np.interp(th[rw], _RW_T, _RW_LAM)
        C[rw] = np.interp(th[rw], _RW_CT, _RW_C)
        R[rw] = np.interp(th[rw], _RW_RT, _RW_RHO)
    if ip.any():
        L[ip] = np.interp(th[ip], _IP_T, _IP_LAM)
        C[ip], R[ip] = _IP_C, _IP_RHO
    return L, R, C

# Specific heat of steel c_a(theta) [J/kgK], EN 1993-1-2 Eq. 3.2.a,b,c,d.
def steel_ca(theta):
    th = np.asarray(theta, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(th < 600.0,
                     425.0 + 0.773 * th - 1.69e-3 * th ** 2 + 2.22e-6 * th ** 3,
            np.where(th < 735.0,
                     666.0 + 13002.0 / (738.0 - th),
            np.where(th < 900.0,
                     545.0 + 17820.0 / (th - 731.0), 650.0)))
    return c

# Gas temperature [C] in ISO 834 standard fire curve, t in seconds.
def iso834(t, T0=20.0):
    return T0 + 345.0 * np.log10(8.0 * np.asarray(t, float) / 60.0 + 1.0)

# Dimensions in mm, A in cm^2, d_p in mm (d_p,eff for intumescent).
# Local axes h section depth (for I/H section: the direction normal to flanges), b width.
# Material one of MATERIALS, lam_p, rho_p, c_p are used only by the 'Constant' material.
class ColumnDesign:
    def __init__(self, shape="I/H section", h=300.0, b=300.0, tw=10.0, tf=15.0,
                 A=120.0, protection="Box (board)", dp=25.0, lam_p=0.15,
                 rho_p=600.0, c_p=1200.0, rho_a=7850.0, name="Custom",
                 material=MATERIALS[0]):
        self.name = name
        self.shape, self.protection = shape, protection
        self.material = material
        self.h, self.b, self.tw, self.tf = float(h), float(b), float(tw), float(tf)
        self.A, self.dp = float(A), float(dp)
        self.lam_p, self.rho_p, self.c_p = float(lam_p), float(rho_p), float(c_p)
        self.rho_a = float(rho_a)

        # Input validation.
        if (self.shape not in SHAPES or self.protection not in PROTECTIONS
                or self.material not in MATERIALS):
            raise ValueError("Unknown section shape, protection type or material.")
        if min(self.h, self.b, self.tw, self.tf, self.A, self.dp,
               self.lam_p, self.rho_p, self.c_p, self.rho_a) <= 0:
            raise ValueError("Section and protection values must be positive.")
        if self.shape == "I/H section" and (2 * self.tf >= self.h or self.tw >= self.b):
            raise ValueError("I/H section: need 2 t_f < h and t_w < b.")

    def to_dict(self):
        return {k: getattr(self, k) for k in DESIGN_KEYS}

    @property
    def mat_index(self):
        return MATERIALS.index(self.material)

    # Properties (lambda_p, rho_p, c_p) of the insulation at theta [C].
    def props_at(self, theta):
        L, R, C = insulation_props([self.mat_index], [[float(theta)]],
                                   [self.lam_p], [self.rho_p], [self.c_p])
        return float(L[0, 0]), float(R[0, 0]), float(C[0, 0])

    # Section factor per side.
    """Heated perimeter [m] of ONE side whose outward normal is along the
    depth axis (P_d) and of ONE side whose normal is along the width axis
    (P_w).  2 P_d + 2 P_w = A_p (EN 1993-1-2 Table 4.3, 4-sided).
    unprotected=True gives the per-side perimeter used for the bare
    section of the Eq. 4 limit (box value on the concave sides of an
    I/H section, i.e. the shadow effect; the outer flange face as is)."""
    def side_perimeters(self, unprotected=False):
        h, b, tw = self.h / 1e3, self.b / 1e3, self.tw / 1e3 # Convert [mm] to [m].
        box = unprotected or self.protection.startswith("Box")
        if self.shape == "I/H section":
            return b, (h if box else h + b - tw)
        if self.shape == "Square/rect. hollow":
            return b, h
        if unprotected:
            return math.pi * h / 4.0, math.pi * h / 4.0
        return (h, h) if box else (math.pi * h / 4.0, math.pi * h / 4.0)

    def ApV_faces(self, orient="x", unprotected=False):
        """Per-face section factor A_p,k/V [1/m] for plan faces FACES, with the
        section depth h along plan axis `orient` ('x' or 'y').
        unprotected=True: A_m,k/V of the bare section (Eq. 4 limit)."""
        Pd, Pw = self.side_perimeters(unprotected)
        V = self.A * 1e-4
        if orient == "x":
            return np.array([Pd, Pd, Pw, Pw]) / V
        return np.array([Pw, Pw, Pd, Pd]) / V

    # Half plan dimensions (hx, hy) [m] to the outside of the protection."""
    def half_size(self, orient="x"):
        d = self.dp / 1e3
        hd, hw = self.h / 2e3 + d, self.b / 2e3 + d
        return (hd, hw) if orient == "x" else (hw, hd)

    # Per-face A_m,k/V [1/m] of the bare section (Eq. 4 limit).
    def AmV_faces(self, orient="x"):
        return self.ApV_faces(orient, unprotected=True)


# Default designs.  Section data: Australian hot-rolled UC (AS/NZS 3679.1),
# HEB and EN 10219 hollow-section tables (SHS areas from nominal geometry
# with outer corner radius 2t).  "Constant" protection properties are typical
# generic values for each material type (ECCS / Franssen & Vila Real tables).
# The rock wool and intumescent entries use the paper's temperature dependent
# material models (Figs. 2 and 3); the "paper case" entries are the paper's
# validation sections and thicknesses (Table 1), sized there so that the
# regular EC3 method reaches theta_a,crit at the R time in ISO 834.
# All are indicative, not product data: use values assessed for the product
# (EN 13381-4 / -8) for design.
_C, _RW, _IP = MATERIALS
_GYP = dict(protection="Box (board)", material=_C, lam_p=0.20, rho_p=800,
            c_p=1700)
_FSB = dict(protection="Box (board)", material=_C, lam_p=0.15, rho_p=600,
            c_p=1200)
_MFS = dict(protection="Contour (spray / paint)", material=_C, lam_p=0.12,
            rho_p=300, c_p=1200)
_VCS = dict(protection="Contour (spray / paint)", material=_C, lam_p=0.12,
            rho_p=350, c_p=1200)
_RWB = dict(protection="Box (board)", material=_RW, lam_p=0.037, rho_p=170,
            c_p=880)
_RWC = dict(_RWB, protection="Contour (spray / paint)")
_INT = dict(protection="Contour (spray / paint)", material=_IP, lam_p=0.30,
            rho_p=100, c_p=1200)
_UC = "I/H section"
_SHS = "Square/rect. hollow"
_HEB300 = dict(shape=_UC, h=300, b=300, tw=11.0, tf=19.0, A=149.1)
_RHS200 = dict(shape=_SHS, h=200, b=200, tw=10.0, tf=10.0, A=72.6)
_RHS150 = dict(shape=_SHS, h=150, b=100, tw=5.0, tf=5.0, A=23.4)


def _shs_area(b, t):
    return (4 * (b - 4 * t) * t + 3 * math.pi * t * t) / 100.0      # cm2


PRESETS = {
    "310UC137 - gypsum board box 2×13 mm":
        dict(shape=_UC, h=321, b=309, tw=13.8, tf=21.7, A=175.0, dp=26, **_GYP),
    "310UC96.8 - fibre-silicate board box 20 mm":
        dict(shape=_UC, h=308, b=305, tw=9.9, tf=15.4, A=123.0, dp=20, **_FSB),
    "250UC89.5 - mineral fibre spray 20 mm":
        dict(shape=_UC, h=260, b=256, tw=10.5, tf=17.3, A=114.0, dp=20, **_MFS),
    "200UC52.2 - vermiculite-cement spray 25 mm":
        dict(shape=_UC, h=206, b=204, tw=8.0, tf=12.5, A=66.6, dp=25, **_VCS),
    "310UC96.8 - intumescent d_p,eff 6 mm (paper model)":
        dict(shape=_UC, h=308, b=305, tw=9.9, tf=15.4, A=123.0, dp=6.0, **_INT),
    "250x250x9 SHS - fibre-silicate board 20 mm":
        dict(shape=_SHS, h=250, b=250, tw=9.0, tf=9.0, A=_shs_area(250, 9),
             dp=20, **_FSB),
    "200x200x9 SHS - rock wool board 25 mm (paper model)":
        dict(shape=_SHS, h=200, b=200, tw=9.0, tf=9.0, A=_shs_area(200, 9),
             dp=25, **_RWB),
    "HEB 300 - rock wool 12.8 mm, R45 / 600 °C (paper case 4)":
        dict(dp=12.8, **_HEB300, **_RWC),
    "HEB 300 - intumescent d_p,eff 2.5 mm, R45 / 600 °C (paper case 8)":
        dict(dp=2.5, **_HEB300, **_INT),
    "HEB 300 - rock wool 34.1 mm, R90 / 600 °C (paper case 26)":
        dict(dp=34.1, **_HEB300, **_RWC),
    "RHS 200x200x10 - rock wool 6.2 mm, R30 / 600 °C (paper case 2)":
        dict(dp=6.2, **_RHS200, **_RWB),
    "RHS 200x200x10 - intumescent 1.3 mm, R30 / 600 °C (paper case 6)":
        dict(dp=1.3, **_RHS200, **_INT),
    "RHS 150x100x5 - rock wool 10.0 mm, R30 / 650 °C (paper case 3)":
        dict(dp=10.0, **_RHS150, **_RWB),
    "RHS 150x100x5 - intumescent 1.9 mm, R30 / 650 °C (paper case 7)":
        dict(dp=1.9, **_RHS150, **_INT),
}
for _v in PRESETS.values():
    _v.setdefault("rho_a", 7850.0)

def _col(v, n):
    return np.broadcast_to(np.asarray(v, float), (n,)).astype(float)

# Unprotected steel (used for the Eq. 4 theta_a,unp limit): EN 1991-1-2 / EN 1993-1-2
# natural-fire values, as in the paper's validation and the SiF 2022 method.
ALPHA_C, EPS_M, SIGMA = 35.0, 0.7, 5.67e-8

# --------------------------------------------------------------------------
#  Simulation Engine
# --------------------------------------------------------------------------

def unprotected_steel_history(t, Tg, AmV, rho_a=7850.0, T0=20.0, dt_max=5.0):
    """Bare steel temperature with one adiabatic surface temperature per side
    (SiF 2022 Sigma-formula, without shadow factor):

        d_theta = sum_k (A_m,k/V)/(c_a rho_a) h_net,k dt
        h_net,k = alpha_c (theta_g,k - theta) + eps_m sigma [(theta_g,k+273)^4 - (theta+273)^4]

    Tg (nt, n, k), AmV (n, k) [1/m], 0 = obstructed side.  Sub-steps of at
    most dt_max (EN 1993-1-2: dt <= 5 s) with linear interpolation of Tg."""
    t = np.asarray(t, float)
    nt, n = len(t), AmV.shape[0]
    ra = _col(rho_a, n)
    th = np.empty((nt, n))
    th[0] = T0
    a = th[0].copy()
    for i in range(nt - 1):
        dt = t[i + 1] - t[i]
        ns = max(1, int(math.ceil(dt / dt_max - 1e-9)))
        h = dt / ns
        for s in range(ns):
            f = (s + 0.5) / ns
            g = Tg[i] + f * (Tg[i + 1] - Tg[i])
            q = (ALPHA_C * (g - a[:, None])
                 + EPS_M * SIGMA * ((g + 273.0) ** 4 - (a[:, None] + 273.0) ** 4))
            a = a + (AmV * q).sum(axis=1) / (steel_ca(a) * ra) * h
        th[i + 1] = a
    return th


def protected_steel_history(t, Tg, ApV, dp, lam_p, rho_p, c_p, rho_a=7850.0,
                            T0=20.0, mat=0, cap=None):
    """Fire protected steel temperature, Sigma-formulas of Jokinen & Ranua
    (SiF 2024) Eqs. 4-8: EN 1993-1-2 Eq. 4.27 applied to each side k as a
    "virtual" section exposed on that side only, partial changes summed.

    t      : (nt,) times [s]
    Tg     : (nt, n, k) adiabatic surface (gas) temperature on side k [C]
    ApV    : (n, k) section factor of each side A_p,k/V [1/m]; 0 = obstructed
             side (disregarded, i.e. adiabatic; lowers n of Eq. 5)
    dp     : d_p,eff [m];  lam_p, rho_p, c_p: values for material 0
    mat    : index into MATERIALS (temperature dependent models 1, 2)
    cap    : (nt, n) unprotected steel temperature for the Eq. 4 limit, or None
    (dp ... mat may be scalars or (n,) arrays).  Returns theta_a (nt, n) [C].

      theta_p,k   = (theta_g,k + theta_a)/2                              (8)
      Phi_k       = c_p,k rho_p,k d_p,eff (A_p,k/V) / (c_a rho_a)        (7)
      d_theta_a,k = lam_p,k (A_p,k/V)(theta_g,k - theta_a) / (d_p,eff c_a rho_a (1 + Phi_k/3)) dt
                    - (e^(Phi_k/10) - 1) d_theta_g,k ,
                    but d_theta_a,k >= 0 if d_theta_g,k > 0               (6)
      d_theta_a   = sum_k d_theta_a,k                                    (5)
      theta_a,t+1 = theta_a,t + d_theta_a  but <= max(theta_unp,0..t)    (4)
    With one side carrying the whole A_p/V this is the regular EC3 Eq. 4.27
    with temperature dependent insulation properties (Eqs. 1-3)."""
    t = np.asarray(t, float)
    Tg = np.asarray(Tg, float)
    ApV = np.atleast_2d(np.asarray(ApV, float))
    nt, n = len(t), ApV.shape[0]
    if Tg.ndim == 2:
        Tg = Tg[:, None, :]
    if Tg.shape != (nt, n, ApV.shape[1]):
        raise ValueError("Tg must have shape (len(t), n_columns, n_sides).")
    dp, lam, rp, cp_, ra = (_col(v, n) for v in (dp, lam_p, rho_p, c_p, rho_a))
    mat = np.broadcast_to(np.asarray(mat, int), (n,))
    capmax = None if cap is None else np.maximum.accumulate(cap, axis=0)
    th = np.empty((nt, n))
    th[0] = T0
    for i in range(nt - 1):
        dt = t[i + 1] - t[i]
        a = th[i]
        ca_ra = (steel_ca(a) * ra)[:, None]
        g = Tg[i]
        dTg = Tg[i + 1] - g
        L, R, C = insulation_props(mat, 0.5 * (g + a[:, None]), lam, rp, cp_)
        phi = C * R * dp[:, None] * ApV / ca_ra
        d = (L * ApV * (g - a[:, None]) / (dp[:, None] * ca_ra * (1.0 + phi / 3.0)) * dt
             - (np.exp(phi / 10.0) - 1.0) * dTg)
        d = np.where((dTg > 0.0) & (d < 0.0), 0.0, d)
        new = a + d.sum(axis=1)
        if capmax is not None:
            new = np.minimum(new, capmax[i])
        th[i + 1] = new
    return th

# Sample gas temperature exposure at points on plan at each face of each column.
# Each face is sampled at n_samples points spread evenly across the part of its width that lies inside the compartment.
# pts     : (n, 4, 2)            face centre points [m]
# samples : (n, 4, n_samples, 2) sample points across each face [m]
# exposed : (n, 4)               False = face against a compartment wall
def column_faces(columns, rect, walls_adiabatic=True, n_samples=9):
    x0, y0, x1, y1 = rect
    n = len(columns)
    pts = np.zeros((n, 4, 2))
    samples = np.zeros((n, 4, n_samples, 2))
    exposed = np.ones((n, 4), bool)
    s = np.linspace(0.0, 1.0, n_samples)
    tol = 1e-6

    def span(lo, hi, a, b):
        lo, hi = max(lo, a), min(hi, b)
        return (lo, hi) if hi >= lo else ((lo + hi) / 2,) * 2

    for j, c in enumerate(columns):
        hx, hy = c.design.half_size(c.orient)
        xp, xm = min(c.x + hx, x1), max(c.x - hx, x0)
        yp, ym = min(c.y + hy, y1), max(c.y - hy, y0)
        ax_ = span(c.x - hx, c.x + hx, x0, x1)
        ay_ = span(c.y - hy, c.y + hy, y0, y1)
        along_x = ax_[0] + s * (ax_[1] - ax_[0])
        along_y = ay_[0] + s * (ay_[1] - ay_[0])
        pts[j] = [(xp, along_y.mean()), (xm, along_y.mean()),
                  (along_x.mean(), yp), (along_x.mean(), ym)]
        samples[j, 0] = np.column_stack([np.full_like(s, xp), along_y])
        samples[j, 1] = np.column_stack([np.full_like(s, xm), along_y])
        samples[j, 2] = np.column_stack([along_x, np.full_like(s, yp)])
        samples[j, 3] = np.column_stack([along_x, np.full_like(s, ym)])

        # Points are inside the compartment (a face beyond a wall is moved onto it).
        if walls_adiabatic:
            on_wall = [c.x + hx >= x1 - tol, c.x - hx <= x0 + tol,
                       c.y + hy >= y1 - tol, c.y - hy <= y0 + tol]
            exposed[j] = ~np.array(on_wall)
    return pts, samples, exposed

# Gas exposure and protected steel temperature history of each column.
# p  : fire parameters (as App.get_params).
# cp : dict dt [s], walls (bool: faces against walls are adiabatic).
def simulate_columns(rect, columns, p, cp):
    if not columns:
        raise ValueError("No columns.")
    
    m = fs.model(rect, p)
    L = m.L
    dt = float(cp["dt"])
    t_end = m.t_total + max(900.0, 0.1 * m.t_total)        # Add post burn-out cooling tail.
    if t_end / dt > 400000:                              
        dt = t_end / 400000
    t = np.append(np.arange(0.0, t_end, dt), t_end)
    pts, samples, exposed = column_faces(columns, rect, cp["walls"])
    n, ns = len(columns), samples.shape[2]
    u = np.clip(fs.path_coord(samples.reshape(-1, 2), rect, p["direction"]),
                0.0, L)
    
    # Side temperature uses average of the gas temperature across face width.
    Tg = m.field(u, t).reshape(len(t), n, 4, ns).mean(axis=3)
    ApV = np.array([c.design.ApV_faces(c.orient) for c in columns]) * exposed
    AmV = np.array([c.design.AmV_faces(c.orient) for c in columns]) * exposed
    D = [c.design for c in columns]
    args = dict(dp=np.array([d.dp for d in D]) / 1e3,
                lam_p=np.array([d.lam_p for d in D]),
                rho_p=np.array([d.rho_p for d in D]),
                c_p=np.array([d.c_p for d in D]),
                rho_a=np.array([d.rho_a for d in D]),
                mat=np.array([d.mat_index for d in D]),
                T0=p["T_amb"])
    unprot = unprotected_steel_history(t, Tg, AmV, args["rho_a"], p["T_amb"])
    steel = protected_steel_history(t, Tg, ApV, cap=unprot, **args)
    imax = steel.argmax(axis=0)

    # Same column under standard ISO 834 cruve using regular EC3 method assuming uniform exposure.
    t_iso = np.arange(0.0, 6 * 3600.0 + 1.0, min(dt, 10.0))
    Tiso = iso834(t_iso, p["T_amb"])
    iso_cache, t_eq, iso_curves = {}, np.full(n, np.nan), []
    for j, c in enumerate(columns):
        key = (tuple(sorted(c.design.to_dict().items())), float(ApV[j].sum()))
        if key not in iso_cache:
            one = {k: (v[j] if isinstance(v, np.ndarray) else v)
                   for k, v in args.items()}
            th = protected_steel_history(t_iso, Tiso[:, None, None],
                                         [[ApV[j].sum()]], **one)[:, 0]
            iso_cache[key] = np.maximum.accumulate(th)
        th = iso_cache[key]
        iso_curves.append(th)
        smax = steel[imax[j], j]
        if smax <= th[-1]:
            t_eq[j] = np.interp(smax, th, t_iso) / 60.0
    return SimpleNamespace(m=m, t=t, dt=dt, Tg=Tg, steel=steel, unprot=unprot,
                           ApV=ApV, AmV=AmV, exposed=exposed, pts=pts,
                           samples=samples,
                           Tmax=steel.max(axis=0), t_max=t[imax] / 60.0,
                           gas_max=Tg.max(axis=(0, 2)), t_eq=t_eq,
                           t_iso=t_iso, iso=iso_curves, p=p, cp=cp, rect=rect)

# Column grid inside rect: first column at (x0+ox, y0+oy), then every sx, sy metres up to the far walls (inclusive).
def grid_positions(rect, sx, sy, ox, oy):
    x0, y0, x1, y1 = rect
    if sx <= 0 or sy <= 0:
        raise ValueError("Grid spacings must be positive.")
    xs = np.arange(x0 + ox, x1 + 1e-6, sx)
    ys = np.arange(y0 + oy, y1 + 1e-6, sy)
    xs, ys = xs[xs >= x0 - 1e-6], ys[ys >= y0 - 1e-6]
    return [(float(x), float(y)) for y in ys for x in xs]
