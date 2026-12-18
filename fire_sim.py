"""
Improved Travelling Fire Methodology (iTFM) Model
----------------------------------------------------------------------------
Based on paper: Rackauskaite, E., Hamel, C., Law, A., & Rein, G. (2015). Improved formulation
of travelling fires and application to concrete and steel structures", Structures 3, 250-260.

Simulates ceiling gas temperature field T(x, t) of a fire travelling along rectangular compartment.

Fire travels in single direction dividing compartment into near-field with hot flame temperatures,
reduced by flapping, and far-field with cooler smoke temperatures calcualted using Alpert's ceiling
jet correlation.

Use it as 'import fire_sim as fs'

Equations from Paper
----------------------------------------------------------------------------
Local burning time:
  (1)  t_b = q_f / Q''
Min/max possible fire size in terms of length along fire path:
  (2)  L_f,min/max = s_min/max t_b
Total heat release rate:
  (4)  Q = A_f Q''
Area burning:
  (5)  A_f = L L*_t W
Dimensionless fire size:
  (6)  L* = L_f / L
Fire spread rate:
  (7)  s = L_f / t_b
Total fire duration:
  (8)  t_total = t_b (1/L* + 1)
Location of leading edge relative to end of compartment where fire started:
  (9)  x_dot = s t
Ceiling gas temperature:
  (10) T(x,t) = T_inf + 5.38/H (L L*_t W Q'' / |x + 0.5 L L*_t - x_dot_t|)^(2/3)
Near-field region conditions:
  (11) T(x,t) = T_nf_max if T_ff > T_nf_max or |x + 0.5 L L*_t - x_dot_t| <= 0.5 L L*_t
Fire growth state conditions:
  (12) x_dot <= L : x_dot_t = s t,  L*_t = min(L*, s t / L)
  (13) x_dot >  L : x_dot_t = L,    L*_t = 1 + (L_f - s t) / L
Reduced near-field temperatures due to flame flapping:
  (14) T_f = T_inf + [T_nf_max (2 r_x1 + L_f) - 2 T_inf r_x2] / f
             + [32.28 Q^(2/3) / (H f)] * (r_2^(1/3) - r_x2^(1/3))
  (15) r_2 = f/2
  (16) r_x1 = max(0, r_0 - L_f/2)
  (17) r_x2 = max(L_f/2, r_0)
  (19) r_0 = Q (5.38 / (H (T_nf_max - T_inf)))^(3/2)

Assumptions
----------------------------------------------------------------------------
* The model has no cooling phase, after burn-out the gas returns to ambient T_inf.
* Only for rectangular compartments with line fire front travelling in one axis
* Distribution of fuel density is considered unifrom across compartment.
* Discretisation: time step min(t_total/2000, t_b/25), at least 1 s and
  at most 5000 steps; spatial step min(L/1000, L_f/25) with 1001 to 2001
  points.
"""

import math
import numpy as np
from types import SimpleNamespace

# --------------------------------------------------------------------------
#  iTFM model
# --------------------------------------------------------------------------

# Ceiling gas temperatures using iTFM.
class iTFM:
    def __init__(self, L, W, H, Qpp, qf_MJ, Lstar, T_inf=20.0, T_nf_max=1200.0,
                 theta_deg=6.5, s_min=0.1e-3, s_max=19.3e-3):

        # Input validation.
        if min(L, W, H, Qpp, qf_MJ) <= 0:
            raise ValueError("L, W, H, Q'' and q_f must all be positive.")
        if not 0.0 < Lstar <= 1.0:
            raise ValueError("Fire size must be in (0, 100] %.")
        if T_nf_max <= T_inf:
            raise ValueError("T_nf_max must be greater than the ambient temperature.")
        if not 0.0 <= theta_deg < 90.0:
            raise ValueError("Flapping angle must be in [0, 90) degrees.")

        # Model parameters.
        self.L, self.W, self.H = float(L), float(W), float(H)
        self.Qpp = float(Qpp)
        self.qf = float(qf_MJ) * 1000.0  # Convert from MJ/m2 to kJ/m2
        self.Lstar = float(Lstar)
        self.T_inf, self.T_nf_max = float(T_inf), float(T_nf_max)
        self.theta = math.radians(theta_deg)
        self.flapping = theta_deg > 0

        # Calculating fire properties
        self.t_b = self.qf / self.Qpp                       # Eq. 1
        self.Lf_min = s_min * self.t_b                      # Eq. 2
        self.Lf_max = s_max * self.t_b
        self.Lf = self.Lstar * self.L                       # Eq. 6
        self.Q = self.Lf * self.W * self.Qpp                # Eqs. 4-5
        self.s = self.Lf / self.t_b                         # Eq. 7
        self.t_total = self.t_b * (1.0 / self.Lstar + 1.0)  # Eq. 8
        
        self.f = self.flapping_length(self.Lf)

        # Calculating reduced near-field temperatures 
        self.Tf = (self.reduced_near_field(self.Q, self.Lf) if self.flapping else self.T_nf_max)

    # Leading edge x_dot_t [m] and burning length L L*_t [m] for time(s) t [s]. 
    def front(self, t):
        st = self.s * np.asarray(t, float)
        xt = np.minimum(st, self.L)                                                  # Eq. 9
        Lb = np.where(st <= self.L, np.minimum(self.Lf, st), self.Lf + self.L - st)  # Eqs. 12-13
        return xt, np.maximum(Lb, 0.0)

    # Eqs. 12-13 multiplied out by L, so trailing edge exactly 0 while fire grows
    # and leading edge exactly L while it decays (no round-off at the end walls).
    def state(self, t):
        xt, Lb = self.front(t)
        return xt, Lb / self.L

    # Length of ceiling where flame flapping occurs (inferred from Fig. 3).
    def flapping_length(self, Lf):
        return Lf + 2.0 * self.H * math.tan(self.theta)

    # Reduced near-field temperatures, Eqs. 14-19.
    def reduced_near_field(self, Q, Lf):
        if self.f <= 0.0:
            return self.T_nf_max
        
        r0 = Q * (5.38 / (self.H * (self.T_nf_max - self.T_inf))) ** 1.5  # Eq. 19
        r2 = self.f / 2.0                                                 # Eq. 15

        # Integration limits clamped as per Appendix B
        rx1 = min(max(0.0, r0 - Lf / 2.0), max(r2 - Lf / 2.0, 0.0))       # Eq. 16
        rx2 = min(max(Lf / 2.0, r0), r2)                                  # Eq. 17

        # Eq. 14
        Tf = (self.T_inf
              + (self.T_nf_max * (2.0 * rx1 + Lf) - 2.0 * self.T_inf * rx2) / self.f
              + 32.28 * Q ** (2.0 / 3.0) / (self.H * self.f)
              * (r2 ** (1.0 / 3.0) - rx2 ** (1.0 / 3.0)))
        return min(Tf, self.T_nf_max) # Reduced temperatures cannot exceed maximum possible.

    # Array of temperatures across entire near-field.
    def near_field_temp(self, Lst):
        return np.full_like(np.asarray(Lst, float), self.Tf)

    # Tolerance for whether point is considered near or far.
    TOL = 1e-9

    # Gas temperature array (len(t), len(x)) [C]
    def field(self, x, t):
        x = np.asarray(x, float)[None, :]
        xt, Lb = self.front(np.asarray(t, float))
        Tnear = self.near_field_temp(Lb)[:, None]
        xt, Lb = xt[:, None], Lb[:, None]

        Q = Lb * self.W * self.Qpp                                                   # Eqs. 4-5
        r = np.abs(x + 0.5 * Lb - xt)

        with np.errstate(divide="ignore", invalid="ignore"):
            Tff = self.T_inf + 5.38 / self.H * (Q / np.maximum(r, 1e-9)) ** (2 / 3)  # Eq. 10
        
        T = np.where(Tff > Tnear, Tnear, Tff)
        near = ((x >= xt - Lb - self.TOL) & (x <= xt + self.TOL))                    # Eq. 11
        T = np.where(near, Tnear, T)
        return np.where(Lb > 0, T, self.T_inf)

# --------------------------------------------------------------------------
#  Simulation Engine
# --------------------------------------------------------------------------

# Direction of fire travel
DIRS = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}

# Discrete time points [s] for running fire simulation.
def time_grid(m, t_end=None):
    t_end = m.t_total if t_end is None else t_end
    dt = max(1.0, min(m.t_total / 2000.0, m.t_b / 25.0), t_end / 5000.0)
    return np.append(np.arange(0.0, t_end, dt), t_end), dt

# Discrete spatial points [m] along the fire path for sampling.
def space_grid(m):
    nx = int(np.clip(math.ceil(m.L / min(m.L / 1000.0, m.Lf / 25.0)) + 1, 1001, 2001))
    return np.linspace(0.0, m.L, nx)

# Initialise iTFM model on compartment (rect) and the fire parameters (p).
def model(rect, p):
    L, W = path_dims(rect, p["direction"])
    return iTFM(L, W, p["H"], p["Qpp"], p["qf"], p["fire_pct"] / 100.0,
                p["T_amb"], p["T_nf_max"], p["flap_deg"],
                p["s_min"] * 1e-3, p["s_max"] * 1e-3)

# Run travelling fire simulation.
def simulate(rect, probes, p):
    m = model(rect, p)
    t, dt = time_grid(m)
    xs = space_grid(m)
    field = m.field(xs, t).astype(np.float32)
    if probes:
        up = np.clip(path_coord(np.array(probes, float), rect, p["direction"]), 0.0, m.L)
        Tp = m.field(up, t)
    else:
        Tp = np.zeros((len(t), 0))
    xt, Lb = m.front(t)
    return SimpleNamespace(m=m, t=t, dt=dt, xs=xs, field=field, Tp=Tp,
                           xt=xt, Lb=Lb, Tnear=m.near_field_temp(Lb),
                           L=m.L, W=m.W, rect=rect, p=p)

# Length/width of compartment from its corner coordinates, based on direction of fire. 
def path_dims(rect, direction):
    x0, y0, x1, y1 = rect
    lx, ly = x1 - x0, y1 - y0
    return (lx, ly) if direction in ("+x", "-x") else (ly, lx)

# Distance from the fire origin edge along the fire path [m].
def path_coord(pts, rect, direction):
    x0, y0, x1, y1 = rect
    pts = np.atleast_2d(pts)
    x, y = pts[:, 0], pts[:, 1]
    return {"+x": x - x0, "-x": x1 - x, "+y": y - y0, "-y": y1 - y}[direction]
