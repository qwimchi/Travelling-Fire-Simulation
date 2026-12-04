"""
Travelling Fire Simulator
-------------------------

Based on: Rackauskaite, Hamel, Law, Rein (2015) "Improved Formulation of
Travelling Fires and Application to Concrete and Steel Structures"

What it does:
- Draw a 2D compartment outline.
- Set ceiling height H, fuel load, heat release rate, fire size,
  flapping angle and two methods of fire spread:
    - "line"   : a straight front sweeping across the plan at any angle, the
                 paper's travelling fire generalised to any direction.
    - "radial" : the fire spreads outwards in all directions from one or more
                 ignition points.
- The ceiling gas temperature field is animated over the plan.
- Projects can be saved / loaded (JSON)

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

import json
import math
import sys
from dataclasses import dataclass, asdict
from types import SimpleNamespace

import numpy as np
import matplotlib
from matplotlib.path import Path

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                   NavigationToolbar2Tk)
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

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

def example_layout():
    outline = [(0, 0), (40, 0), (40, 24), (0, 24)]
    return outline

# ---------------------------------------------------------------------------
# APPLICATION GUI 
# ---------------------------------------------------------------------------

class App:
    #Interactive Tkinter + Matplotlib GUI for 2D travelling fire simulations.

    FIELDS = [("Ceiling height H (m)", "H", "3.6"),
              ("Fuel load qf (MJ/m²)", "qf", "570"),
              ("HRR per area Q'' (kW/m²)", "Qpp", "500"),
              ("Fire size (% of max front dist.)", "fire_pct", "10"),
              ("Line-front angle (° 0=+x 90=+y)", "angle_deg", "0"),
              ("Flapping angle θ (°)", "flap_deg", "6.5"),
              ("Ambient temp T_amb (°C)", "T_amb", "20")]

    MODES = [
        ("Outline: click vertices (right/dbl-click closes)", "outline"),
        ("Set ignition point(s) for radial spread", "ignite"),
        ("Delete ignition point (click)", "delete"),
    ]

    def __init__(self, root):
        self.root = root
        root.title("Travelling Fire Simulator")

        self.outline = []
        self.closed = False
        self.ignitions = []
        self.res = None
        self.playing = False

        # Matplotlib handles and animation state
        self.im = None
        self.vline_q = None
        self.vline_t = None
        self.preview = None
        self.qmap = None
        self.t_avg = None
        self._frame_cache = {}
        self.step = 1
        self.vars = {}

        self.build_ui()
        self.load_example()

    # ---------- UI construction ----------
    def build_ui(self):
        left = ttk.Frame(self.root, padding=6)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self.root)
        right.pack(side="right", fill="both", expand=True)

        # 1. Floor plan & ignition tools
        ttk.Label(left, text="1. Floor plan & ignitions", font=("", 10, "bold")).pack(anchor="w")
        self.mode = tk.StringVar(value="outline")
        for txt, val in self.MODES:
            ttk.Radiobutton(left, text=txt, variable=self.mode, value=val).pack(anchor="w")

        row = ttk.Frame(left)
        row.pack(fill="x", pady=2)
        ttk.Button(row, text="Close outline", command=self.close_outline).pack(side="left")
        ttk.Button(row, text="Rectangle…", command=self.rectangle).pack(side="left", padx=2)
        ttk.Button(row, text="Undo", command=self.undo).pack(side="left")

        row = ttk.Frame(left)
        row.pack(fill="x", pady=2)
        ttk.Button(row, text="Clear all", command=self.clear).pack(side="left")
        ttk.Button(row, text="Paper example", command=self.load_example).pack(side="left", padx=2)

        row = ttk.Frame(left)
        row.pack(fill="x", pady=2)
        ttk.Button(row, text="Save project…", command=self.save_project).pack(side="left")
        ttk.Button(row, text="Load project…", command=self.load_project).pack(side="left", padx=2)

        row = ttk.Frame(left)
        row.pack(fill="x", pady=2)
        self.snap = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="Snap to grid (m):", variable=self.snap).pack(side="left")
        self.grid_step = tk.StringVar(value="0.5")
        ttk.Entry(row, textvariable=self.grid_step, width=6).pack(side="left")

        # 2. Fire parameters
        ttk.Separator(left).pack(fill="x", pady=6)
        ttk.Label(left, text="2. Fire parameters", font=("", 10, "bold")).pack(anchor="w")
        grid = ttk.Frame(left)
        grid.pack(fill="x")

        ttk.Label(grid, text="Fire spread mode").grid(row=0, column=0, sticky="w")
        self.spread = tk.StringVar(value="line")
        cb = ttk.Combobox(
            grid, textvariable=self.spread, values=["line", "radial"], width=8, state="readonly"
        )
        cb.grid(row=0, column=1, padx=4, pady=1)
        cb.bind("<<ComboboxSelected>>", self.on_spread_change)

        for idx, (label, key, default) in enumerate(self.FIELDS, start=1):
            ttk.Label(grid, text=label).grid(row=idx, column=0, sticky="w")
            self.vars[key] = tk.StringVar(value=default)
            ttk.Entry(grid, textvariable=self.vars[key], width=8).grid(row=idx, column=1, padx=4, pady=1)

        # 3. Simulation actions
        ttk.Separator(left).pack(fill="x", pady=6)
        ttk.Label(left, text="3. Simulate", font=("", 10, "bold")).pack(anchor="w")
        ttk.Button(left, text="▶ Run simulation", command=self.run).pack(fill="x", pady=2)

        ttk.Separator(left).pack(fill="x", pady=6)
        self.info = tk.StringVar(value="")
        ttk.Label(
            left, textvariable=self.info, justify="left", wraplength=320, font=("Consolas", 9)
        ).pack(anchor="w")

        # Right side: 2D ceiling gas map + horizontal colorbar + HRR / avg room temp plots
        self.fig = Figure(figsize=(12, 6.2))
        self.ax = self.fig.add_axes([0.06, 0.25, 0.46, 0.68])
        self.cax = self.fig.add_axes([0.06, 0.11, 0.46, 0.025])
        self.ax_q = self.fig.add_axes([0.62, 0.56, 0.35, 0.37])
        self.ax_t = self.fig.add_axes([0.62, 0.11, 0.35, 0.35])

        self.norm = Normalize(20, 1200)
        self.fig.colorbar(
            ScalarMappable(self.norm, cmap="inferno"),
            cax=self.cax,
            orientation="horizontal",
            label="Ceiling gas temperature (°C)",
        )

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, right, pack_toolbar=False)
        self.toolbar.pack(fill="x")

        bar = ttk.Frame(right)
        bar.pack(fill="x")
        self.play_btn = ttk.Button(bar, text="Play ⏵", width=8, command=self.toggle_play)
        self.play_btn.pack(side="left", padx=4)
        self.scale = tk.Scale(
            bar,
            from_=0,
            to=1,
            orient="horizontal",
            showvalue=False,
            command=lambda v: self.update_frame(int(float(v))),
        )
        self.scale.pack(side="left", fill="x", expand=True)
        self.time_lbl = ttk.Label(bar, text="t = 0.0 min", width=22)
        self.time_lbl.pack(side="left", padx=4)

        self.status = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.status).pack(anchor="w")

        self.canvas.mpl_connect("button_press_event", self.on_click)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)

    # Align horizontal colorbar width to the rendered floor-plan axes box.
    def sync_colorbar_width(self):
        self.ax.apply_aspect()
        pos = self.ax.get_position()
        bar_h = 0.025
        bar_y = max(0.06, pos.y0 - 0.11)
        self.cax.set_position([pos.x0, bar_y, pos.width, bar_h])

    # ---------- Geometry & interaction helpers ----------

    # Snap coordinates (x, y) to grid step if grid snapping is enabled.
    def snapped(self, x, y):
        if self.snap.get():
            try:
                g = float(self.grid_step.get())
                if g > 0.0:
                    return round(x / g) * g, round(y / g) * g
            except ValueError:
                pass
        return float(x), float(y)

    # Return True if point (x, y) lies inside the closed compartment outline.
    def inside(self, x, y):
        return self.closed and len(self.outline) >= 3 and Path(np.array(self.outline)).contains_point((x, y))

    # Place a default ignition point inside the plan when switching to radial mode.
    def on_spread_change(self, *_):
        if (
            self.spread.get() == "radial"
            and not self.ignitions
            and self.closed
            and len(self.outline) >= 3
        ):
            pts = np.array(self.outline, dtype=float)
            candidates = ((pts.min(axis=0) + pts.max(axis=0)) / 2.0, pts.mean(axis=0))
            for cand in candidates:
                if self.inside(*cand):
                    self.ignitions.append(self.snapped(*cand))
                    self.status.set(
                        "Radial spread: ignition point placed near center; click to add more."
                    )
                    break
        self.invalidate()

    # Update rubber-band preview line while drawing an open outline.
    def on_motion(self, ev):
        if self.preview is None:
            return
        if (
            ev.inaxes is self.ax
            and ev.xdata is not None
            and ev.ydata is not None
            and self.mode.get() == "outline"
            and self.outline
            and not self.closed
        ):
            start = self.outline[-1]
            x, y = self.snapped(ev.xdata, ev.ydata)
            self.preview.set_data([start[0], x], [start[1], y])
        else:
            self.preview.set_data([], [])
        self.canvas.draw_idle()

    # Handle mouse clicks on the floor-plan axes for drawing, ignitions, and deletion.
    def on_click(self, ev):
        if ev.inaxes is self.ax or ev.xdata is None or ev.ydata is None or self.toolbar.mode != "":
            return

        mode = self.mode.get()
        x, y = self.snapped(ev.xdata, ev.ydata)

        if mode == "outline":
            if self.closed:
                self.status.set("Outline is already closed; use Undo or Clear all to redraw.")
                return
            if ev.button == 3 or ev.dblclick:
                self.close_outline()
                return
            if ev.button == 1:
                self.outline.append((x, y))
                self.invalidate()

        elif mode == "ignite" and ev.button == 1:
            if not self.closed:
                self.status.set("Close the compartment outline first.")
                return
            if not self.inside(x, y):
                self.status.set("Ignition point must be inside the compartment outline.")
                return
            self.ignitions.append((x, y))
            self.spread.set("radial")
            self.status.set(
                f"{len(self.ignitions)} ignition point(s) active; spread mode set to radial."
            )
            self.invalidate()

        elif mode == "delete" and ev.button == 1:
            if not self.ignitions:
                return
            dists = [math.hypot(gx - ev.xdata, gy - ev.ydata) for gx, gy in self.ignitions]
            nearest_idx = int(np.argmin(dists))
            if dists[nearest_idx] <= 1.5:
                self.ignitions.pop(nearest_idx)
                self.status.set(f"Removed ignition point; {len(self.ignitions)} remaining.")
                self.invalidate()

    # Close the drawn polygon outline if at least 3 vertices exist.
    def close_outline(self):
        if len(self.outline) < 3:
            self.status.set("Need at least 3 vertices to close the outline.")
            return
        self.closed = True
        self.invalidate()

    # Prompt for dimensions and create a rectangular compartment outline.
    def rectangle(self):
        L = simpledialog.askfloat("Rectangle", "Length in x (m):", initialvalue=40.0, minvalue=0.1)
        W = simpledialog.askfloat("Rectangle", "Width in y (m):", initialvalue=24.0, minvalue=0.1)
        if L and W:
            self.outline = [(0.0, 0.0), (float(L), 0.0), (float(L), float(W)), (0.0, float(W))]
            self.closed = True
            self.ignitions = []
            self.invalidate(fit=True)

    # Step backward through ignitions, closed outline state, or outline vertices.
    def undo(self):
        if self.ignitions:
            self.ignitions.pop()
        elif self.closed:
            self.closed = False
        elif self.outline:
            self.outline.pop()
        self.invalidate()

    # Reset outline, ignitions, and simulation state.
    def clear(self):
        self.outline = []
        self.ignitions = []
        self.closed = False
        self.mode.set("outline")
        self.invalidate(fit=True)

    # Load the default compartment example.
    def load_example(self):
        self.outline = list(example_layout())
        self.ignitions = []
        self.closed = True
        self.vars["H"].set("3.6")
        self.spread.set("line")
        self.invalidate(fit=True)

    # Clear stale simulation results and redraw plots/summary.
    def invalidate(self, fit=False):
        self.playing = False
        self.play_btn.config(text="Play ⏵")
        self.res = None
        self.t_avg = None
        self._frame_cache.clear()
        self.draw_plan(fit=fit)
        self.draw_series()
        self.update_info()

    # ---------- Project persistence ----------

    # Save compartment outline, ignitions, and parameters to a JSON file.
    def save_project(self):
        p = self.get_params()
        if p is None:
            return
        fn = filedialog.asksaveasfilename(
            defaultextension=".json", filetypes=[("Project JSON", "*.json")]
        )
        if not fn:
            return
        payload = {
            "outline": self.outline,
            "closed": self.closed,
            "ignitions": self.ignitions,
            "params": asdict(p),
        }
        with open(fn, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        self.status.set(f"Saved project to {fn}")

    # Load compartment outline, ignitions, and parameters from a JSON file.
    def load_project(self):
        fn = filedialog.askopenfilename(filetypes=[("Project JSON", "*.json")])
        if not fn:
            return
        try:
            with open(fn, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.outline = [(float(v[0]), float(v[1])) for v in d.get("outline", [])]
            self.closed = bool(d.get("closed", len(self.outline) >= 3))
            self.ignitions = [(float(v[0]), float(v[1])) for v in d.get("ignitions", [])]
            params = d.get("params", {})
            for k, v in params.items():
                if k in self.vars:
                    self.vars[k].set(str(v))
                elif k == "spread_mode" and v in ("line", "radial"):
                    self.spread.set(v)
        except Exception as exc:
            messagebox.showerror("Load project", f"Could not read project file:\n{exc}")
            return
        self.invalidate(fit=True)
        self.status.set(f"Loaded project from {fn}")

    # ---------- Parameter validation & summary ----------

    # Parse and validate numeric GUI inputs into a FireParams instance.
    def get_params(self):
        try:
            v = {k: float(entry_var.get()) for k, entry_var in self.vars.items()}
        except ValueError:
            messagebox.showerror("Invalid input", "All fire parameters must be valid numbers.")
            return None

        if (
            v["H"] <= 0.0
            or v["qf"] <= 0.0
            or v["Qpp"] <= 0.0
            or not (0.0 < v["fire_pct"] <= 100.0)
            or v["flap_deg"] < 0.0
        ):
            messagebox.showerror("Invalid input",
                                 "Check parameter bounds:\n"
                                 "H, qf, Q'' > 0\n"
                                 "0 < fire size ≤ 100 %\n"
                                 "flapping angle ≥ 0°\n")
            return None

        return FireParams(spread_mode=self.spread.get(), **v)

    # Construct FireModel or report a descriptive error in the status bar.
    def make_model(self, p):
        try:
            return FireModel(self.outline, p, self.ignitions)
        except ValueError as exc:
            self.status.set(str(exc))
            return None

    # Refresh the left-hand summary of geometry, spread rate, and fire limits.
    def update_info(self):
        if not (self.closed and len(self.outline) >= 3):
            self.info.set("Draw and close an outline (or load an example) to begin.")
            return
        p = self.get_params()
        if p is None:
            return
        model = self.make_model(p)
        if model is None:
            self.info.set(
                "Radial spread selected: choose 'Set ignition point(s)' and click inside the plan."
            )
            return

        L = model.q_max
        lo, hi = fire_limits(p, L)
        Lf = (p.fire_pct / 100.0) * L
        tb = burn_time(p)
        s = max(Lf, 1e-6) / tb
        warn = "" if lo <= Lf <= hi * 1.0001 else "\n(!) Fire size outside valid range"
        spread_desc = (
            f"line front ({p.angle_deg:g}°)"
            if p.spread_mode == "line"
            else f"radial ({len(self.ignitions)} ignition pt(s))"
        )

        txt = (
            f"Floor area:     {model.area:.0f} m²\n"
            f"Spread mode:    {spread_desc}\n"
            f"Max front dist: {L:.1f} m\n"
            f"Burn time tb:   {tb / 60.0:.1f} min\n"
            f"Valid Lf range: {lo / L * 100.0:.2f}% - {hi / L * 100.0:.1f}%\n"
            f"Burning depth:  Lf = {Lf:.1f} m ({p.fire_pct:g}%)\n"
            f"Spread rate:    {s * 1000.0:.2f} mm/s\n"
            f"Burnout time:   {(L + Lf) / s / 60.0:.0f} min{warn}"
        )
        if self.res is not None and self.t_avg is not None:
            txt += (
                f"\n\nNear-field T_nf: {self.res.Tnf:.0f} °C"
                f"\nPeak HRR Q_max: {self.res.ser.Q.max() / 1000.0:.2f} MW"
                f"\nAvg room temp:  {self.t_avg.mean():.0f} °C"
            )
        self.info.set(txt)

    # ---------- Plotting & animation ----------

    # Draw compartment outline, ignition markers, and ceiling gas temperature map.
    def draw_plan(self, fit=False):
        ax = self.ax
        xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.clear()
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        self.im = None

        pts = np.array(self.outline, dtype=float) if self.outline else np.zeros((0, 2))
        if fit or xl == (0.0, 1.0):
            if len(pts):
                margin = 0.08 * max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 5.0)
                xl = (float(pts[:, 0].min() - margin), float(pts[:, 0].max() + margin))
                yl = (float(pts[:, 1].min() - margin), float(pts[:, 1].max() + margin))
            else:
                xl, yl = (-2.0, 42.0), (-2.0, 26.0)

        poly = None
        if self.closed and len(pts) >= 3:
            poly = Polygon(pts, closed=True, fill=False, ec="k", lw=2.0, zorder=4)
            ax.add_patch(poly)
        elif len(pts):
            ax.plot(pts[:, 0], pts[:, 1], "k-o", lw=2.0, zorder=4)

        r = self.res
        if r is not None and poly is not None:
            xmin, ymin = pts.min(axis=0)
            xmax, ymax = pts.max(axis=0)
            n = 140
            GX, GY = np.meshgrid(np.linspace(xmin, xmax, n), np.linspace(ymin, ymax, n))
            self.qmap = r.model.q(np.column_stack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
            self._frame_cache.clear()
            self.im = ax.imshow(
                self.frame_image(0),
                extent=(xmin, xmax, ymin, ymax),
                origin="lower",
                cmap="inferno",
                vmin=r.p.T_amb,
                vmax=max(r.p.T_pnf, r.p.T_amb + 1.0),
                zorder=1,
                interpolation="bilinear",
            )
            self.im.set_clip_path(poly)

            # Show directional spread arrow for line fronts
            if r.model.mode == "line":
                d = r.model.n
                a0 = np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0]) - d * (r.L / 2.0)
                ax.annotate(
                    "",
                    xy=a0 + d * 0.25 * r.L,
                    xytext=a0,
                    zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color="cyan", lw=2.0),
                )
                ax.text(
                    *(a0 + d * 0.03 * r.L),
                    "fire spread",
                    color="cyan",
                    fontsize=8,
                    zorder=6,
                    va="bottom",
                )

        if self.ignitions:
            g = np.array(self.ignitions, dtype=float)
            ax.plot(
                g[:, 0],
                g[:, 1],
                "*",
                color="red",
                mec="white",
                ms=15,
                zorder=9,
                label="ignition",
            )

        (self.preview,) = ax.plot([], [], "--", color="tab:red", lw=1.2, zorder=9)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.set_title("Floor plan" if r is None else "Ceiling Gas Temperature")
        self.sync_colorbar_width()
        self.canvas.draw_idle()

    # Return cached 2D ceiling gas temperature array from gas_map at time step index i.
    def frame_image(self, i):
        if i not in self._frame_cache:
            self._frame_cache[i] = gas_map(self.res, self.qmap, i)
        return self._frame_cache[i]

    # Compute average room temperature from gas_map across interior points for each step.
    def compute_average_room_temp(self):
        r = self.res
        q_in = r.model._q_in
        if q_in.size == 0:
            return np.full_like(r.t, r.p.T_amb, dtype=float)
        return np.array([float(np.mean(gas_map(r, q_in, i))) for i in range(len(r.t))])

    # Plot total heat release rate Q(t) and average room temperature T_avg(t) histories.
    def draw_series(self):
        self.ax_q.clear()
        self.ax_t.clear()
        self.vline_q = None
        self.vline_t = None

        for ax, ylabel in (
            (self.ax_q, "Heat release rate (MW)"),
            (self.ax_t, "Avg room temp (°C)"),
        ):
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)

        self.ax_t.set_xlabel("Time (min)")

        r = self.res
        if r is None or self.t_avg is None:
            self.ax_q.set_title("Run a simulation to view Q(t) and avg room temp")
        else:
            tm = r.t / 60.0
            color = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"][0]
            self.ax_q.plot(tm, r.ser.Q / 1000.0, color=color, lw=1.8)
            self.ax_q.set_title("Total Heat Release Rate", fontsize=9)
            self.vline_q = self.ax_q.axvline(0.0, color="k", lw=1.0)

            self.ax_t.plot(tm, self.t_avg, color=color, lw=1.8)
            self.ax_t.set_title("Average Room Temp", fontsize=9)
            self.vline_t = self.ax_t.axvline(0.0, color="k", lw=1.0)

        self.canvas.draw_idle()

    # Update gas temperature map, time markers, and time readout for frame index i.
    def update_frame(self, i):
        r = self.res
        if r is None:
            return
        i = max(0, min(int(i), len(r.t) - 1))
        if self.im is not None:
            self.im.set_data(self.frame_image(i))
        t_min = float(r.t[i] / 60.0)
        if self.vline_q is not None:
            self.vline_q.set_xdata([t_min, t_min])
        if self.vline_t is not None:
            self.vline_t.set_xdata([t_min, t_min])
        self.ax.set_title(f"Ceiling gas temperature,  t = {t_min:.1f} min")
        self.time_lbl.config(text=f"t = {t_min:.1f} / {r.t[-1] / 60.0:.0f} min")
        self.sync_colorbar_width()
        self.canvas.draw_idle()

    # ---------- Simulation & playback control ----------

    # Validate inputs, run simulation, and initialize time slider.
    def run(self):
        if not (self.closed and len(self.outline) >= 3):
            messagebox.showinfo("Floor plan", "Draw and close an outline first.")
            return
        p = self.get_params()
        if p is None:
            return
        if p.spread_mode == "radial" and not self.ignitions:
            messagebox.showinfo(
                "Ignition",
                "Radial spread requires at least one ignition point inside the outline.",
            )
            return

        self.playing = False
        self.play_btn.config(text="Play ⏵")
        self.res = simulate(self.outline, p, self.ignitions)
        self.t_avg = self.compute_average_room_temp()

        n = len(self.res.t)
        self.scale.config(to=max(1, n - 1))
        self.scale.set(0)
        self.step = max(1, n // 300)

        self.draw_plan()
        self.draw_series()
        self.update_info()
        self.update_frame(0)
        self.status.set(
            f"Done: near-field T_nf = {self.res.Tnf:.0f} °C, "
            f"peak HRR = {self.res.ser.Q.max() / 1000.0:.2f} MW, "
            f"avg room temp = {self.t_avg.mean():.0f} °C."
        )

    # Start or pause animation playback.
    def toggle_play(self):
        if self.res is None:
            self.run()
            if self.res is None:
                return
        self.playing = not self.playing
        self.play_btn.config(text="Pause ⏸" if self.playing else "Play ⏵")
        if self.playing:
            if int(self.scale.get()) >= len(self.res.t) - 1:
                self.scale.set(0)
            self.tick()

    # Advance animation frame on a periodic timer while playing.
    def tick(self):
        if not self.playing or self.res is None:
            return
        nxt = int(self.scale.get()) + self.step
        if nxt >= len(self.res.t) - 1:
            nxt = len(self.res.t) - 1
            self.playing = False
            self.play_btn.config(text="Play ⏵")
        self.scale.set(nxt)
        self.update_frame(nxt)
        if self.playing:
            self.root.after(60, self.tick)


def main():
    root = tk.Tk()
    root.geometry("1580x840")
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()