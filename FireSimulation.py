"""Travelling fire simulation model.

Based on:

Rackauskaite, E., Hamel, C., Law, A., & Rein, G. (2015). Improved formulation of
travelling fires and application to concrete and steel structures. structures
(Oxford), 3, 250-260. https://doi.org/10.1016/j.istruc.2015.06.001

Van Coile, R., Hopkin, D., Elhami-Khorasani, N., & Gernay, T. (2021).
Demonstrating adequate safety for a concrete column exposed to fire, using
probabilistic methods. Fire and Materials, 45(7), 918-928.
https://doi.org/10.1002/fam.2835


How the 2D generalisation works
-------------------------------

Refer to project report for derivation of equations

Every point of the floor plan gets a "front coordinate" q = the distance the
fire front must travel to reach it (line front: distance along the spread
direction; radial: distance to the nearest ignition point).  With spread rate
s = Lf / tb the burning region at time t is the band  s*t - Lf <= q <= s*t
(Lf = burning depth, tb = local burning time, exactly as in the paper), clipped
to the outline. The burning area Af comes from the outline, so Q = Af*Q''
follows the shape of the plan. The paper's Alpert far-field/near-field equations
are then applied with r = |q - 0.5 * (Ro + Ri)|, where Ro is the distance of the
leading edge and Ri is for trailing edge. 

Simplifications
---------------
* Spread distances are straight lines; walls/obstructions inside a non-convex
  outline do not delay the front.
* Temperatures are ceiling gas temperatures (as in the paper). 
"""

import csv
import json
import math
import os
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from matplotlib.path import Path

# ------------------------------------------------------------------------------
#  MODEL
# ------------------------------------------------------------------------------



# Default fire conditions.
@dataclass
class FireParams:
    H: float = 3.6            # ceiling height [m]
    qf: float = 570.0         # fuel load density [MJ/m2]
    Qpp: float = 500.0        # heat release rate per area [kW/m2]
    fire_pct: float = 10.0    # fire size = burning depth Lf as % of the max front distance
    flap_deg: float = 6.5     # flapping angle theta [deg]
    T_amb: float = 20.0       # ambient [C]
    T_pnf: float = 1200.0     # peak near-field temperature [C]
    s_min: float = 0.0001     # min spread rate [m/s]
    s_max: float = 0.0193     # max spread rate [m/s]
    spread_mode: str = "line" # "line" or "radial"
    angle_deg: float = 0.0    # line front direction (0 = +x, 90 = +y)

# Geometry of fire spread over the floor plan (front coordinate q).
class FireModel:
        def __init__(self, outline, p, ignitions=None):
            # Compartment outline
            self.poly = np.asarray(outline, float)
            # Ignition points
            self.ign = np.asarray(ignitions, float).reshape(-1, 2) if ignitions else np.zeros((0, 2))
            # Fire spread mode & angle
            self.mode = p.spread_mode
            self.angle_deg = p.angle_deg

            if self.mode == "line":
                angle_rad = math.radians(self.angle_deg)
                self.n = np.array([math.cos(angle_rad), math.sin(angle_rad)])
                self.u0 = float((self.poly @ self.n).min())  # Eq. (2)

            # Discretise compartment into grid cells
            lo, hi = self.poly.min(axis=0), self.poly.max(axis=0)
            dx, dy = 0.05, 0.05  # fixed grid size [m]
            self.dx = dx
            self.dy = dy
            self.dA = dx * dy

            # Grid points
            gx = lo[0] + (np.arange(int(math.ceil((hi[0] - lo[0]) / dx))) + 0.5) * dx
            gy = lo[1] + (np.arange(int(math.ceil((hi[1] - lo[1]) / dy))) + 0.5) * dy
            X, Y = np.meshgrid(gx, gy)
            pts = np.c_[X.ravel(), Y.ravel()]

            # Keep only grid points inside the compartment
            inside_pts = pts[Path(self.poly).contains_points(pts)]

            # Evaluate front coordinate for both interior points and polygon vertices
            q_in = self.q(inside_pts)
            q_verts = self.q(self.poly)
            self._q_in = q_in
            self._q_sorted = np.sort(q_in)
            q_in_max = float(q_in.max()) if q_in.size else 0.0
            self.q_max = max(q_in_max, float(q_verts.max()), 1e-6)

            # Total compartment floor area
            self.area = len(q_in) * self.dA

        # Evaluate front coordinate q at arbitrary (N, 2) points.
        def q(self, pts):
            
            arr = np.asarray(pts, float).reshape(-1, 2)
            if self.mode == "line":
                return np.maximum(arr @ self.n - self.u0, 0.0)  # Eq. (1), Eq. (3)
            elif self.mode == "radial":
                if len(self.ign) == 0:
                    raise ValueError("Radial spread needs at least one ignition point.")
                return np.sqrt(
                    (arr[:, None, 0] - self.ign[None, :, 0]) ** 2
                    + (arr[:, None, 1] - self.ign[None, :, 1]) ** 2
                ).min(axis=1)  # Eq. (4)
            raise ValueError(f"Spread mode not specified {self.mode!r}")

        #Floor area with front coordinate q(p) <= x.
        def area_below(self, x):
 
            return np.searchsorted(self._q_sorted, x, side="right") * self.dA
        
# Front coordinate of every sample point, split per element.
def element_q(samples, model):
    if not samples:
        return []
    q = model.q(np.vstack(samples))
    out, k = [], 0
    for s in samples:
        out.append(q[k:k + len(s)])
        k += len(s)
    return out

# Eq. (5): local burning time tb = qf / Q'' [s].
def burn_time(p):
    return p.qf * 1000.0 / p.Qpp # *1000.0 for unit conversion from kJ to KW

#Eq. (6): min / max burning depth from realistic spread rates [m].
def fire_limits(p, L):
    tb = burn_time(p)
    return min(p.s_min * tb, L), min(p.s_max * tb, L)

#Eq. (7): fire spread rate [m/s].
def fire_spread_rate(p, Lf):
    tb = burn_time(p)
    return min(max(Lf / tb, p.s_min), p.s_max)

# Burning band [Ri, Ro] in front coordinate, its thickness, area and total heat release rate
def fire_series(model, p, Lf, t):
    s = fire_spread_rate(p, Lf)
    st = s * np.asarray(t, float)
    Ro = np.minimum(st, model.q_max) # Eq. 10
    Ri = np.minimum(np.maximum(0.0, st - Lf), model.q_max) # Eq. 11
    tau = np.maximum(Ro - Ri, 0.0) # Eq. 12
    A = np.maximum(model.area_below(Ro) - model.area_below(Ri), 0.0)
    Q = A * p.Qpp # Eq. 13
    return SimpleNamespace(t=np.asarray(t, float), s=s, Ro=Ro, Ri=Ri, tau=tau, A=A, Q=Q)

#Eq. (14)-(17): near-field temperature reduced by flame flapping.
def reduced_near_field(p, Lf, Q):
    if p.flap_deg <= 0:
        return p.T_pnf # fixed peak near-field temperature without flapping
        
    f = 2.0 * p.H * math.tan(math.radians(p.flap_deg)) # Eq.(18)
    if f <= 0.0:
            return float(p.T_nf)

    r1, r2 = Lf / 2.0, f / 2.0 # Eq.(20), Eq.(21)
    r0 = Q * (5.38 / (p.H * (p.T_pnf - p.T_amb))) ** 1.5      # Eq.(24)
    rx1 = min(max(0.0, r0 - r1), max(0.0, r2 - r1)) # Eq.(22)
    rx2 = min(max(r1, r0), r2) # Eq.(23)

    Tnf = (p.T_amb
          + (p.T_pnf * (2 * rx1 + Lf) - 2 * p.T_amb * rx2) / f
          + 32.28 * Q ** (2 / 3) / (p.H * f) * (r2 ** (1 / 3) - rx2 ** (1 / 3))) # Eq.(19)
    return float(min(max(Tnf, p.T_amb), p.T_pnf))

# Ceiling gas temperature [C] at front coordinate q (arrays broadcast).
# Alpert far field with r > tau/2; near field inside the burning band.
def gas_core(q, Ro, Ri, tau, Q, p, Tnf):
    r = np.abs(q - 0.5 * (Ro + Ri))
    with np.errstate(divide="ignore", invalid="ignore"):
        Tff = p.T_amb + 5.38 / p.H * (Q / np.maximum(r, 1e-6)) ** (2.0 / 3.0)
    T = np.minimum(Tff, Tnf)                      # far field cannot exceed near field
    T = np.where(r <= 0.5 * tau, Tnf, T) # Eq.(17)
    return np.where(Q <= 0, p.T_amb, T)

# Gas temperature at front coordinates q (any shape) at time index i.
def gas_map(res, q, i):
    s = res.ser
    return gas_core(q, s.Ro[i], s.Ri[i], s.tau[i], s.Q[i], res.p, res.Tnf)

# Ceiling gas temperature [C] at each column: shape (n_columns, n_times).
def column_gas_histories(res, columns):
    q = res.model.q(columns)[:, None]
    s = res.ser
    return gas_core(q, s.Ro, s.Ri, s.tau, s.Q, res.p, res.Tnf)

# Build the simulation time grid with fixed time step.
def time_vector(p, L, Lf):
    dt = 10.0 # fixed simulation time step [s]
    s = fire_spread_rate(p, Lf)
    t_total = (L + Lf) / s  # Eq. (9)
    return np.arange(0.0, t_total + dt, dt), float(dt), t_total, s

# Run the travelling fire simulation.
def simulate(outline, p, ignitions=None):
    model = FireModel(outline, p, ignitions)
    L = model.q_max
    Lf = p.fire_pct / 100.0 * L
    t, dt, t_total, s = time_vector(p, L, Lf)
    ser = fire_series(model, p, Lf, t)
    Tnf = reduced_near_field(p, Lf, float(ser.Q.max()))
    lo, hi = fire_limits(p, L)
    return SimpleNamespace(t=t, dt=dt, model=model, ser=ser, L=L,
                           area=model.area, Lf=Lf, Tnf=Tnf, tb=burn_time(p),
                           t_total=t_total, s=s, lo=lo, hi=hi, p=p)