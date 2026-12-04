"""Tkinter and Matplotlib application for the travelling fire model."""

import csv
import json
import math
import os
from dataclasses import asdict

import numpy as np
import matplotlib
from matplotlib.path import Path

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                   NavigationToolbar2Tk)
from matplotlib.patches import Polygon
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator

import ColumnIntegrity as ci
from FireSimulation import (
    FireModel,
    FireParams,
    burn_time,
    column_gas_histories,
    fire_limits,
    gas_map,
    simulate,
)

# Whether point (x, y) is inside the outline or within tol of its edge.
def on_plan(outline, x, y, tol=0.05):

    if Path(np.asarray(outline, float)).contains_point((x, y)):
        return True
    pt = np.array((x, y), float)
    for a, b in zip(outline, outline[1:] + outline[:1]):
        a, b = np.array(a, float), np.array(b, float)
        w = np.clip((pt - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
        if np.linalg.norm(pt - a - w * (b - a)) <= tol:
            return True
    return False

def example_layout():
    outline = [(0, 0), (40, 0), (40, 24), (0, 24)]
    return outline

def column_paper_layout():
    outline = [(0, 0), (30, 0), (30, 14.3), (0, 14.3)]
    columns = [(6.0 * i, 7.15 * j) for j in range(3) for i in range(6)]
    return outline, columns

# ---------------------------------------------------------------------------
# APPLICATION GUI 
# ---------------------------------------------------------------------------

#Interactive Tkinter + Matplotlib GUI for 2D travelling fire simulations.
class App:

    # Design fire conditions.
    FIELDS = [("Ceiling height H (m)", "H", "3.6"),
              ("Fuel load qf (MJ/m²)", "qf", "570"),
              ("HRR per area Q'' (kW/m²)", "Qpp", "500"),
              ("Fire size (% of max front dist.)", "fire_pct", "10"),
              ("Line-front angle (° 0=+x 90=+y)", "angle_deg", "0"),
              ("Flapping angle θ (°)", "flap_deg", "6.5"),
              ("Ambient temp T_amb (°C)", "T_amb", "20")]

    # App interaction modes.
    MODES = [("Outline: click vertices (right/dbl-click closes)", "outline"),
             ("Set ignition point(s) for radial spread", "ignite"),
             ("Place column(s) (click)", "column"),
             ("Delete column / ignition point (click)", "delete")]

    # Design columns.
    COLUMN_FIELDS = [("Section side b (mm)", "b"),
                     ("Buckling length L (m)", "L"),
                     ("Number of bars", "n_bars"),
                     ("Bar diameter (mm)", "bar_dia"),
                     ("Clear cover (mm)", "cover"),
                     ("Concrete fc mean (MPa)", "fc_mean"),
                     ("Concrete fc st.dev (MPa)", "fc_sd"),
                     ("Steel fy mean (MPa)", "fy_mean"),
                     ("Steel fy st.dev (MPa)", "fy_sd"),
                     ("Permanent load PGk (kN)", "PGk"),
                     ("Imposed load PQk (kN)", "PQk"),
                     ("Moisture content (% mass)", "moisture"),
                     ("Target reliability", "Ps_target")]

    def __init__(self, root):
        self.root = root
        root.title("Travelling Fire Simulator")

        self.outline = []
        self.closed = False
        self.ignitions = []
        self.columns = []
        self.col_res = None
        self.col_cp = None
        self.res = None
        self.playing = False

        # Matplotlib handles and animation state.
        self.im = None
        self.vline_q = None
        self.vline_t = None
        self.preview = None
        self.qmap = None
        self.t_avg = None
        self._frame_cache = {}
        self.step = 1
        self.vars = {}
        self.custom_xlim = None
        self.custom_ylim = None

        self.build_ui()
        self.load_example()

    # ---------- UI construction ----------
    def build_ui(self):
        right = ttk.Frame(self.root)
        right.pack(side="right", fill="both", expand=True)
        book = ttk.Notebook(self.root)
        book.pack(side="left", fill="y")

        left = ttk.Frame(book, padding=6)
        book.add(left, text="Fire")
        coltab = ttk.Frame(book, padding=6)
        book.add(coltab, text="Columns")

        # 1. Floor plan & ignition tools.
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

        ttk.Label(left, text="Floor plan view limits (m)", font=("", 10, "bold")).pack(
            anchor="w", pady=(6, 0)
        )
        limits = ttk.Frame(left)
        limits.pack(fill="x")
        self.limit_vars = {}
        for row_idx, (axis, low_name, high_name) in enumerate(
            (("X", "xmin", "xmax"), ("Y", "ymin", "ymax"))
        ):
            ttk.Label(limits, text=f"{axis} min").grid(row=row_idx, column=0, sticky="w")
            self.limit_vars[low_name] = tk.StringVar()
            ttk.Entry(limits, textvariable=self.limit_vars[low_name], width=8).grid(
                row=row_idx, column=1, padx=4, pady=1
            )
            ttk.Label(limits, text=f"{axis} max").grid(row=row_idx, column=2, sticky="w")
            self.limit_vars[high_name] = tk.StringVar()
            ttk.Entry(limits, textvariable=self.limit_vars[high_name], width=8).grid(
                row=row_idx, column=3, padx=4, pady=1
            )
        row = ttk.Frame(left)
        row.pack(fill="x", pady=2)
        ttk.Button(row, text="Apply limits", command=self.apply_plot_limits).pack(side="left")
        ttk.Button(row, text="Auto limits", command=self.reset_plot_limits).pack(
            side="left", padx=2
        )

        # 2.1. Fire parameters.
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

        # 2.2. Columns parameters
        ttk.Label(coltab, text="Column layout", font=("", 10, "bold")).pack(anchor="w")
        ttk.Label(coltab, text="Click-to-place and delete tools are on the Fire tab.",
                    wraplength=320).pack(anchor="w")
        row = ttk.Frame(coltab)
        row.pack(fill="x", pady=2)
        ttk.Button(row, text="Column grid…", command=self.column_grid).pack(side="left")
        ttk.Button(row, text="Clear columns", command=self.clear_columns).pack(side="left", padx=2)
        ttk.Button(coltab, text="Load column-paper building (30×14.3 m)",
                    command=self.load_column_building).pack(fill="x", pady=2)

        ttk.Separator(coltab).pack(fill="x", pady=6)
        ttk.Label(coltab, text="Column properties", font=("", 10, "bold")).pack(anchor="w")
        grid = ttk.Frame(coltab)
        grid.pack(fill="x")
        defaults = ci.ColumnParams()
        self.col_vars = {}
        for idx, (label, key) in enumerate(self.COLUMN_FIELDS):
            ttk.Label(grid, text=label).grid(row=idx, column=0, sticky="w")
            self.col_vars[key] = tk.StringVar(value=f"{getattr(defaults, key):g}")
            ttk.Entry(grid, textvariable=self.col_vars[key], width=9).grid(
                row=idx, column=1, padx=4, pady=1)

        ttk.Separator(coltab).pack(fill="x", pady=6)
        ttk.Button(coltab, text="Assess columns in travelling fire",
                    command=self.assess_columns).pack(fill="x", pady=2)
        ttk.Button(coltab, text="Show column results",
                    command=self.show_results).pack(fill="x", pady=2)
        ttk.Button(coltab, text="Export results (CSV)…",
                    command=self.export_csv).pack(fill="x", pady=2)

        # 3. Simulation actions.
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
        self.ax = self.fig.add_axes([0.04, 0.24, 0.56, 0.70])
        self.cax = self.fig.add_axes([0.04, 0.11, 0.56, 0.025])
        self.ax_q = self.fig.add_axes([0.65, 0.56, 0.32, 0.37])
        self.ax_t = self.fig.add_axes([0.65, 0.11, 0.32, 0.35])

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
        if ev.inaxes is not self.ax or ev.xdata is None or ev.ydata is None or self.toolbar.mode != "":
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

        elif mode == "column" and ev.button == 1:
            if not self.closed:
                self.status.set("Close the compartment outline first.")
                return
            if not on_plan(self.outline, x, y):
                self.status.set("Columns must be inside or on the compartment outline.")
                return
            self.columns.append((x, y))
            self.status.set(f"{len(self.columns)} column(s) on the plan.")
            self.columns_changed()

        elif mode == "delete" and ev.button == 1:
            found = [(math.hypot(gx - ev.xdata, gy - ev.ydata), points, i)
                     for points in (self.ignitions, self.columns)
                     for i, (gx, gy) in enumerate(points)]
            if not found:
                return
            dist, points, i = min(found, key=lambda item: item[0])
            if dist <= 1.5:
                points.pop(i)
                if points is self.ignitions:
                    self.status.set(f"Removed ignition point; {len(self.ignitions)} remaining.")
                    self.invalidate()
                else:
                    self.status.set(f"Removed column; {len(self.columns)} remaining.")
                    self.columns_changed()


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
        self.columns = []
        self.closed = False
        self.mode.set("outline")
        self.invalidate(fit=True)

    # Load the default compartment example.
    def load_example(self):
        self.outline = list(example_layout())
        self.ignitions = []
        self.columns = []
        self.closed = True
        self.vars["H"].set("3.6")
        self.spread.set("line")
        self.invalidate(fit=True)

    # Clear stale simulation results and redraw plots/summary.
    def invalidate(self, fit=False):
        self.playing = False
        self.play_btn.config(text="Play ⏵")
        self.res = None
        self.col_res = None
        self.t_avg = None
        self._frame_cache.clear()
        self.draw_plan(fit=fit)
        self.draw_series()
        self.update_info()

    def apply_plot_limits(self):
        try:
            xmin, xmax = float(self.limit_vars["xmin"].get()), float(self.limit_vars["xmax"].get())
            ymin, ymax = float(self.limit_vars["ymin"].get()), float(self.limit_vars["ymax"].get())
        except ValueError:
            messagebox.showerror("Invalid plot limits", "Enter numeric minimum and maximum values.")
            return

        if not all(math.isfinite(value) for value in (xmin, xmax, ymin, ymax)):
            messagebox.showerror("Invalid plot limits", "Plot limits must be finite numbers.")
            return
        if xmin >= xmax or ymin >= ymax:
            messagebox.showerror(
                "Invalid plot limits",
                "Each minimum must be less than its corresponding maximum.",
            )
            return

        self.custom_xlim = (xmin, xmax)
        self.custom_ylim = (ymin, ymax)
        self.draw_plan()

    def reset_plot_limits(self):
        self.custom_xlim = None
        self.custom_ylim = None
        for var in self.limit_vars.values():
            var.set("")
        self.draw_plan(fit=True)

    # ---------- Project persistence ----------

    # Save compartment outline, ignitions, and parameters to a JSON file.
    def save_project(self):
        p = self.get_params()
        cp = self.get_column_params()
        if p is None or cp is None:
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
            "columns": self.columns,
            "column_params": asdict(cp),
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
            self.columns = [(float(v[0]), float(v[1])) for v in d.get("columns", [])]
            saved = {**asdict(ci.ColumnParams()), **d.get("column_params", {})}
            for k, var in self.col_vars.items():
                var.set(f"{float(saved[k]):.10g}")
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

        ax.grid(True, which="both", alpha=0.3)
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

        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7))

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

        # Draw columns
        for i, (cx, cy) in enumerate(self.columns):
            colour = "0.6"
            label = f"C{i + 1}"
            if self.col_res is not None:
                m1 = self.col_res[i]["m1"]
                colour = "limegreen" if m1["ok"] else "red"
                label += f"\n{m1['Pf']:.1e}"
            ax.plot(cx, cy, "s", color=colour, mec="k", ms=9, zorder=8)
            ax.annotate(label, (cx, cy), xytext=(5, 4), textcoords="offset points",
                        fontsize=7, zorder=10, clip_on=True,
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.5))

        # Draw ignition points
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
        if self.custom_xlim is not None:
            xl = self.custom_xlim
        if self.custom_ylim is not None:
            yl = self.custom_ylim
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.set_title("Floor plan" if r is None else "Ceiling Gas Temperature")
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
        self.canvas.draw_idle()

    # ---------- Columns ----------
    def columns_changed(self):
        """Redraw after editing columns; the fire simulation stays valid."""
        self.col_res = None
        self.draw_plan()
        if self.res is not None:
            self.update_frame(int(self.scale.get()))

    def column_grid(self):
        """Place a regular grid of columns over the plan."""
        if not self.closed:
            self.status.set("Close the compartment outline first.")
            return
        sx = simpledialog.askfloat("Column grid", "Spacing in x (m):", initialvalue=8.0, minvalue=0.5)
        sy = simpledialog.askfloat("Column grid", "Spacing in y (m):", initialvalue=8.0, minvalue=0.5)
        if not (sx and sy):
            return
        pts = np.array(self.outline, float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        self.columns = [
            (float(x), float(y))
            for y in np.arange(lo[1], hi[1] + 1e-6, sy)
            for x in np.arange(lo[0], hi[0] + 1e-6, sx)
            if on_plan(self.outline, x, y)
        ]
        self.status.set(f"{len(self.columns)} column(s) placed.")
        self.columns_changed()

    def clear_columns(self):
        self.columns = []
        self.columns_changed()

    def load_column_building(self):
        """Plan and columns of the column paper's reference building."""
        outline, columns = column_paper_layout()
        self.outline, self.columns = list(outline), list(columns)
        self.ignitions = []
        self.closed = True
        self.spread.set("line")
        self.invalidate(fit=True)

    def get_column_params(self):
        """Parse the Columns tab into a validated ColumnParams, or None."""
        try:
            v = {k: float(var.get()) for k, var in self.col_vars.items()}
            for k in ("n_bars", "n_samples"):
                v[k] = int(v[k])
            cp = ci.ColumnParams(**v)
            cp.validate()
        except ValueError as exc:
            messagebox.showerror("Invalid column input", str(exc))
            return None
        return cp

    def busy(self, text):
        self.status.set(text)
        self.root.config(cursor="watch" if text else "")
        self.root.update_idletasks()

    def assess_columns(self):
        """Run the fire (with the current inputs) and assess every column."""
        if not self.columns:
            messagebox.showinfo("Columns", "Place at least one column first.")
            return
        cp = self.get_column_params()
        if cp is None:
            return
        self.res = None
        self.run()
        if self.res is None:
            return
        try:
            gas = column_gas_histories(self.res, self.columns)
            self.busy("Heating column sections…")
            self.col_res = ci.travelling_assessment(
                gas, self.res.t, cp,
                progress=lambda i, n: self.busy(f"Assessing column exposure {i + 1} of {n}…"))
        finally:
            self.busy("")
        self.col_cp = cp
        self.draw_plan()
        self.update_frame(int(self.scale.get()))
        failed = sum(not r["m1"]["ok"] for r in self.col_res)
        worst = max(r["m1"]["Pf"] for r in self.col_res)
        self.status.set(
            f"{len(self.col_res) - failed} of {len(self.col_res)} columns meet the target; "
            f"highest P_f = {worst:.2e} (limit {1 - cp.Ps_target:.1e}).")
        self.show_results()

    def result_rows(self):
        """One tuple per column, in the order of RESULT_HEADINGS."""
        rows = []
        for i, ((x, y), r) in enumerate(zip(self.columns, self.col_res)):
            m1, m2, m3 = r["m1"], r["m2"], r["m3"]
            rows.append((
                f"C{i + 1}", f"{x:.2f}", f"{y:.2f}", f"{r['gas_max']:.0f}",
                f"{r['bar_T_max']:.0f}", f"{r['t_crit'] / 60:.0f}",
                f"{m3['P_mean']:.0f}", f"{m3['P_required']:.0f}",
                f"{m1['Pf']:.2e}", f"{m2['Pf']:.2e}", f"{m1['beta']:.2f}",
                "PASS" if m1["ok"] else "FAIL", "PASS" if m2["ok"] else "FAIL",
                "PASS" if m3["ok"] else "FAIL",
            ))
        return rows

    RESULT_HEADINGS = (
        "Column", "x (m)", "y (m)", "Peak gas (°C)", "Peak bar (°C)", "Critical time (min)",
        "Mean capacity (kN)", "M3 required (kN)", "M1 P_f", "M2 P_f", "M1 beta",
        "M1", "M2", "M3")

    def show_results(self):
        """Table of column results with capacity-time and fragility plots."""
        if self.col_res is None:
            messagebox.showinfo("Column results", "Run 'Assess columns' first.")
            return
        win = tk.Toplevel(self.root)
        win.title("Column integrity results")
        win.geometry("1180x640")
        tree = ttk.Treeview(win, columns=self.RESULT_HEADINGS, show="headings", height=9)
        for h in self.RESULT_HEADINGS:
            tree.heading(h, text=h)
            tree.column(h, width=80, anchor="center")
        for i, row in enumerate(self.result_rows()):
            tree.insert("", "end", iid=str(i), values=row)
        tree.pack(fill="x")

        fig = Figure(figsize=(11, 3.8))
        ax1, ax2 = fig.subplots(1, 2)
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, wspace=0.25)
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        cp, results = self.col_cp, self.col_res
        muE = ci.load_stats(cp)[0]

        def plot(i):
            r = results[i]
            ax1.clear()
            ax2.clear()
            ax1.plot(r["times"] / 60, r["P_mean"], label="mean-value capacity")
            ax1.axhline(r["m3"]["P_required"], color="tab:red", ls="--", label="M3 required")
            ax1.axhline(muE, color="0.4", ls=":", label="mean load")
            ax1.axvline(r["t_crit"] / 60, color="k", lw=0.8)
            ax1.set(xlabel="Time (min)", ylabel="Axial load (kN)", ylim=(0, None),
                    title=f"C{i + 1}: capacity during and after the fire")
            ax1.legend(fontsize=8)
            P = np.sort(r["P_num"])
            ax2.plot(P, (np.arange(len(P)) + 0.5) / len(P), label="Latin hypercube")
            mu, sd = ci.lognormal_params(r["m1"]["mean_num"], max(r["m1"]["sd_num"], 1e-6))
            x = np.linspace(P[0], P[-1], 200)
            ax2.plot(x, ci.norm.cdf((np.log(x) - mu) / sd), "k:", label="lognormal fit")
            ax2.set(xlabel="P_max,num (kN)", ylabel="CDF",
                    title=f"Fragility at {r['t_crit'] / 60:.0f} min")
            ax2.legend(fontsize=8)
            canvas.draw_idle()

        tree.bind("<<TreeviewSelect>>",
                  lambda _e: tree.selection() and plot(int(tree.selection()[0])))
        worst = max(range(len(results)), key=lambda i: results[i]["m1"]["Pf"])
        tree.selection_set(str(worst))
        plot(worst)
        if any(r["end_is_critical"] for r in results):
            ttk.Label(win, foreground="red",
                      text="Warning: capacity is still falling at the end of the analysis "
                           "for at least one column.").pack(anchor="w")

    def export_csv(self, *_):
        """Write fire time series and, if available, the column result table."""
        if self.res is None:
            messagebox.showinfo("Export", "Run a simulation first.")
            return
        fn = filedialog.asksaveasfilename(defaultextension=".csv",
                                          filetypes=[("CSV", "*.csv")])
        if not fn:
            return
        r = self.res
        gas = column_gas_histories(r, self.columns) if self.columns else np.zeros((0, len(r.t)))
        with open(fn, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "HRR_kW", "burning_area_m2"]
                       + [f"gas_C{i + 1}_degC" for i in range(len(gas))])
            for k, t in enumerate(r.t):
                w.writerow([f"{t:.0f}", f"{r.ser.Q[k]:.1f}", f"{r.ser.A[k]:.2f}"]
                           + [f"{g[k]:.1f}" for g in gas])
        message = f"Saved {fn}"
        if self.col_res is not None:
            fn2 = os.path.splitext(fn)[0] + "_columns.csv"
            with open(fn2, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(self.RESULT_HEADINGS)
                w.writerows(self.result_rows())
            message += f" and {fn2}"
        self.status.set(message)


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