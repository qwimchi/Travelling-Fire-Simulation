"""
GUI for Travelling Fire and Column Response Simulator
----------------------------------------------------------------------------
App interface using tkinter + matplotlib.

To run keep all three files in the same folder:
* app_hui.py          the GUI (this file)
* fire_sim.py         travelling fire model (iTFM) imported as fs
* column_response.py  protected steel column model imported as cr

What it does
----------------------------------------------------------------------------
* Define a rectangular compartment with the "Rectangle" button.
* Set ceiling height, fuel load, heat release rate, fire size, flapping angle
  and the direction the fire travels to design fire.
* iTFM computes ceiling gas temperature field and animates over floor plan.
* Probe points record the gas temperature-time curve at any location.
  By default five evenly spaced probes run from wall to wall through centre.
* Columns tab: click to add / delete / select columns, or place them on a
  regular grid (spacing and offset in x and y).
* Each column gets a protected steel design: an I/H or SHS/RHS with contour or box
  protection (pick a default from the drop-down or enter custom design)
* Calculate protected and unprotected steel temperature history of every column,
  the gas temperature at each face, and under standard ISO 834 exposure.
* "Play" animates the temperatures of fire coloured in "inferno" and steel in "hot".
* "Hide animation" / default view displays the peak temperatures of every column.
* With nothing selected the lower graph shows the ceiling gas temperature at the column location
  and the protected steel temperature of the hottest and the coolest column
* A selected column shows the gas at each of its faces.
* All results can be exported to CSV.
"""

import csv
from types import SimpleNamespace

import numpy as np
import matplotlib

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg, NavigationToolbar2Tk)
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

import fire_sim as fs
import column_response as cr


# --------------------------------------------------------------------------
#  Fire Tab GUI
# --------------------------------------------------------------------------

class App:
    FIELDS = [
        ("Ceiling height H (m)", "H", "3.6"),
        ("Fuel load qf (MJ/m²)", "qf", "570"),
        ("HRR per area Q'' (kW/m²)", "Qpp", "500"),
        ("Fire size Lf/L (%)", "fire_pct", "10"),
        ("Flapping angle θ (°)", "flap_deg", "6.5"),
        ("Ambient temp T∞ (°C)", "T_amb", "20"),
        ("Peak flame temp Tnf (°C)", "T_nf_max", "1200"),
        ("Min spread rate (mm/s)", "s_min", "0.1"),
        ("Max spread rate (mm/s)", "s_max", "19.3"),
    ]

    # Create the application state, build both tabs, and load the example setup.
    def __init__(self, root):
        self.root = root
        root.title("Travelling Fire Simulator (iTFM)")
        self.rect, self.probes = None, []
        self.probes_default = True     # probes follow the compartment
        self.res = None
        self.playing = False
        self.im = None
        self.probe_txt = []
        self.vline = None
        self.step = 1
        self.vars = {}
        self.columns, self.col_res, self.col_sel = [], None, []
        self.col_hist = []              # undo stack of column lists
        self.col_anim_on = False        # Columns tab: animation shown
        self.col_playing = False
        self.col_frame = 0
        self.build_ui()
        self.load_example()
        self.col_place_grid(quiet=True)

    # Build the Fire tab controls, plots, playback widgets, and event bindings.
    def build_ui(self):
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True)
        fire_tab, col_tab = ttk.Frame(nb), ttk.Frame(nb)
        nb.add(fire_tab, text="  Fire  ")
        nb.add(col_tab, text="  Columns  ")
        self.notebook = nb
        left = ttk.Frame(fire_tab, padding=6)
        left.pack(side="left", fill="y")
        right = ttk.Frame(fire_tab)
        right.pack(side="right", fill="both", expand=True)

        ttk.Label(left, text="1. Draw", font=("", 10, "bold")).pack(anchor="w")
        row = ttk.Frame(left); row.pack(fill="x", pady=2)
        ttk.Button(row, text="Rectangle", command=self.rectangle).pack(side="left")
        ttk.Button(row, text="Clear all", command=self.clear).pack(side="left")
        ttk.Button(row, text="Undo", command=self.undo).pack(side="left", padx=2)
        row = ttk.Frame(left); row.pack(fill="x", pady=2)
        ttk.Button(row, text="Load case study example", command=self.load_example).pack(side="left")
        row = ttk.Frame(left); row.pack(fill="x", pady=2)
        self.mode = tk.StringVar(value="probe")
        for txt, val in [("Add probe point (click)", "probe"),
                         ("Delete probe point (click)", "delete")]:
            ttk.Radiobutton(left, text=txt, variable=self.mode, value=val).pack(anchor="w")
        row = ttk.Frame(left); row.pack(fill="x", pady=2)
        self.snap = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="Snap to grid (m):", variable=self.snap).pack(side="left")
        self.grid_step = tk.StringVar(value="0.5")
        ttk.Entry(row, textvariable=self.grid_step, width=5).pack(side="left")

        ttk.Separator(left).pack(fill="x", pady=6)
        ttk.Label(left, text="2. Fire", font=("", 10, "bold")).pack(anchor="w")
        grid = ttk.Frame(left); grid.pack(fill="x")
        for i, (lab, key, dflt) in enumerate(self.FIELDS):
            ttk.Label(grid, text=lab).grid(row=i, column=0, sticky="w")
            self.vars[key] = tk.StringVar(value=dflt)
            e = ttk.Entry(grid, textvariable=self.vars[key], width=8)
            e.grid(row=i, column=1, padx=4)
            e.bind("<Return>", lambda _e: self.invalidate())
        n = len(self.FIELDS)
        ttk.Label(grid, text="Fire direction").grid(row=n, column=0, sticky="w")
        self.direction = tk.StringVar(value="+x")
        cb = ttk.Combobox(grid, textvariable=self.direction, values=list(fs.DIRS),
                          width=6, state="readonly")
        cb.grid(row=n, column=1, padx=4)
        cb.bind("<<ComboboxSelected>>", lambda _e: self.direction_changed())

        ttk.Separator(left).pack(fill="x", pady=6)
        ttk.Label(left, text="3. Simulate", font=("", 10, "bold")).pack(anchor="w")
        ttk.Button(left, text="▶ Run simulation", command=self.run).pack(fill="x", pady=1)
        ttk.Button(left, text="Export probe data (CSV)", command=self.export_csv).pack(fill="x", pady=1)
        ttk.Button(left, text="Export T(x, t) field (CSV)", command=self.export_field).pack(fill="x", pady=1)

        ttk.Separator(left).pack(fill="x", pady=6)
        self.info = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.info, justify="left", wraplength=300,
                  font=("Consolas", 9)).pack(anchor="w")

        # right side: figure + player
        self.fig = Figure(figsize=(12, 6.2))
        self.ax = self.fig.add_axes([0.05, 0.25, 0.50, 0.69])
        self.cax = self.fig.add_axes([0.08, 0.09, 0.44, 0.03])
        self.axp = self.fig.add_axes([0.63, 0.58, 0.35, 0.35])
        self.axh = self.fig.add_axes([0.63, 0.09, 0.35, 0.35])
        self.cnorm = Normalize(20, 1200)
        self.cbar = self.fig.colorbar(ScalarMappable(self.cnorm, cmap="inferno"),
                                      cax=self.cax, orientation="horizontal",
                                      label="Ceiling gas temperature (°C)")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, right, pack_toolbar=False)
        self.toolbar.pack(fill="x")
        bar = ttk.Frame(right); bar.pack(fill="x")
        self.play_btn = ttk.Button(bar, text="Play ⏵", width=8, command=self.toggle_play)
        self.play_btn.pack(side="left", padx=4)
        self.scale = tk.Scale(bar, from_=0, to=1, orient="horizontal", showvalue=False,
                              command=lambda v: self.update_frame(int(float(v))))
        self.scale.pack(side="left", fill="x", expand=True)
        self.time_lbl = ttk.Label(bar, text="t = 0 min", width=22)
        self.time_lbl.pack(side="left", padx=4)
        self.status = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.status).pack(anchor="w")
        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.build_columns_ui(col_tab)

    # Round a floor-plan coordinate to the configured grid when snapping is enabled.
    def snapped(self, x, y):
        if self.snap.get():
            try:
                g = float(self.grid_step.get())
                if g > 0:
                    return round(x / g) * g, round(y / g) * g
            except ValueError:
                pass
        return x, y

    # Check whether a mouse event is a valid click on the fire floor-plan axes.
    def _usable(self, ev):
        return (ev.inaxes is self.ax and ev.xdata is not None
                and self.toolbar.mode == "")

    # Return whether a coordinate lies inside the currently defined compartment.
    def inside(self, x, y):
        if self.rect is None:
            return False
        x0, y0, x1, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1

    # Handle floor-plan clicks to add or remove gas-temperature probe points.
    def on_press(self, ev):
        if not self._usable(ev) or ev.button != 1:
            return
        x, y = self.snapped(ev.xdata, ev.ydata)
        mode = self.mode.get()
        if mode == "probe":
            if self.rect is None:
                self.status.set("Define the compartment first (Rectangle…).")
                return
            if not self.inside(x, y):
                self.status.set("Probe point is outside the compartment.")
                return
            self.probes.append((x, y))
            self.probes_default = False
            self.invalidate(keep_result=True)
        elif mode == "delete" and self.probes:
            c = np.array(self.probes)
            k = int(np.argmin(np.hypot(c[:, 0] - ev.xdata, c[:, 1] - ev.ydata)))
            self.probes.pop(k)
            self.probes_default = False
            self.invalidate(keep_result=True)

    # Ask for compartment dimensions and create the rectangular floor plan.
    def rectangle(self):
        lx = simpledialog.askfloat("Rectangle", "Length in x (m):", initialvalue=40, minvalue=0.5)
        ly = simpledialog.askfloat("Rectangle", "Width in y (m):", initialvalue=24, minvalue=0.5)
        if lx and ly:
            self.rect = (0.0, 0.0, lx, ly)
            self.set_default_probes()
            self.invalidate(fit=True)

    # Undo the most recent probe placement or remove the compartment if no probes remain.
    def undo(self):
        if self.probes:
            self.probes.pop()
            self.probes_default = False
        elif self.rect is not None:
            self.rect = None
        self.invalidate()

    # Clear the compartment and all probes, then refresh the Fire tab.
    def clear(self):
        self.rect, self.probes = None, []
        self.probes_default = True
        self.invalidate(fit=True)

    # Load the paper case-study geometry, default fire inputs, and default probes.
    def load_example(self):
        self.rect = (0.0, 0.0, 40.0, 24.0)
        defaults = {k: d for _, k, d in self.FIELDS}
        for k, v in self.vars.items():
            v.set(defaults[k])
        self.direction.set("+x")
        self.set_default_probes()
        self.mode.set("probe")
        self.invalidate(fit=True)

    N_DEFAULT_PROBES = 5

    # Place evenly spaced probes through the compartment centre along the fire path.
    def set_default_probes(self):
        self.probes_default = True
        if self.rect is None:
            self.probes = []
            return
        x0, y0, x1, y1 = self.rect
        f = np.linspace(0.0, 1.0, self.N_DEFAULT_PROBES)
        if self.direction.get() in ("+x", "-x"):
            self.probes = [(float(x0 + a * (x1 - x0)), 0.5 * (y0 + y1)) for a in f]
        else:
            self.probes = [(0.5 * (x0 + x1), float(y0 + a * (y1 - y0))) for a in f]

    # Update default probe positions after a fire-direction change and refresh results.
    def direction_changed(self):
        if self.probes_default:
            self.set_default_probes()
        self.invalidate()

    # Stop playback and invalidate or recompute results after model inputs change.
    def invalidate(self, fit=False, keep_result=False):
        self.playing = False
        self.play_btn.config(text="Play ⏵")
        self.col_refresh(fit)
        if keep_result and self.res is not None:
            self.run(keep_frame=True)
            return
        self.res = None
        self.draw_plan(fit)
        self.draw_history()
        self.update_info()

# --------------------------------------------------------------------------
#  Fire Design Inputs
# --------------------------------------------------------------------------    

    # Read and validate fire-model inputs, returning the parameter dictionary or None.
    def get_params(self, quiet=False):
        try:
            v = {k: float(s.get()) for k, s in self.vars.items()}
        except ValueError:
            if not quiet:
                messagebox.showerror("Input", "All parameters must be numbers.")
            return None
        bad = [k for k in ("H", "qf", "Qpp", "s_min", "s_max") if v[k] <= 0]
        if (bad or not (0 < v["fire_pct"] <= 100) or not (0 <= v["flap_deg"] < 90)
                or v["T_nf_max"] <= v["T_amb"] or v["s_min"] > v["s_max"]):
            if not quiet:
                messagebox.showerror(
                    "Input", "Check values: H, qf, Q'', spread rates > 0; "
                             "0 < fire size ≤ 100 %; 0 ≤ angle < 90°; "
                             "Tnf > T∞; s_min ≤ s_max.")
            return None
        v["direction"] = self.direction.get()
        return v

    # Refresh the information panel with compartment dimensions and derived fire properties.
    def update_info(self):
        if self.rect is None:
            self.info.set("Click 'Rectangle…' to define the compartment.")
            return
        p = self.get_params(quiet=True)
        if p is None:
            self.info.set("Invalid parameters.")
            return
        L, W = fs.path_dims(self.rect, p["direction"])
        m = fs.iTFM(L, W, p["H"], p["Qpp"], p["qf"], p["fire_pct"] / 100,
                 p["T_amb"], p["T_nf_max"], p["flap_deg"],
                 p["s_min"] * 1e-3, p["s_max"] * 1e-3)
        lo, hi = min(m.Lf_min, L), min(m.Lf_max, L)
        warn = "" if lo <= m.Lf <= hi * 1.0001 else "\n!! fire size outside valid range"
        self.info.set(
            f"L={L:.1f} m  W={W:.1f} m\n"
            f"Area {L * W:.0f} m²  L={L:.1f} m  W={W:.1f} m\n"
            f"Local burning time tb = {m.t_b / 60:.1f} min\n"
            f"Valid fire size: {lo / L * 100:.2f} - {hi / L * 100:.1f} %\n"
            f"Design fire Lf = {m.Lf:.2f} m  ({p['fire_pct']:g} %)\n"
            f"Spread {m.s * 1000:.2f} mm/s\n"
            f"Total fire duration {m.t_total / 60:.0f} min\n"
            f"Total heat relese rate Q = {m.Q / 1000:.1f} MW\n"
            f"Flapping length f = {m.f:.2f} m\n"
            f"Near-field T = {m.Tf:.0f} °C")

# --------------------------------------------------------------------------
#  Draw Ceiling Gas Temperature Views
# --------------------------------------------------------------------------
        
    # Draw the compartment, simulated ceiling-gas field, and probe locations.
    def draw_plan(self, fit=False):
        ax = self.ax
        xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.clear()
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        self.im, self.probe_txt = None, []
        if fit or xl == (0.0, 1.0):
            if self.rect is not None:
                x0, y0, x1, y1 = self.rect
                mg = 0.08 * max(x1 - x0, y1 - y0, 5)
                xl, yl = (x0 - mg, x1 + mg), (y0 - mg, y1 + mg)
            else:
                xl, yl = (-2, 42), (-2, 26)
        if self.rect is not None:
            x0, y0, x1, y1 = self.rect
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                   ec="k", lw=2, zorder=4))
            d = self.direction.get()
            if self.res is not None:
                r = self.res
                self.cnorm.vmin, self.cnorm.vmax = r.m.T_inf, r.m.T_nf_max
                self.cbar.update_normal(self.cbar.mappable)
                # the image is the simulation grid itself (one pixel per grid
                # point along the path), so thin fires are not lost
                self.map = (d in ("+x", "-x"), d in ("-x", "-y"))
                h = 0.5 * r.L / (len(r.xs) - 1)          # half a grid step
                ext = ((x0 - h, x1 + h, y0, y1) if self.map[0]
                       else (x0, x1, y0 - h, y1 + h))
                self.im = ax.imshow(self.frame_image(0), extent=ext,
                                    origin="lower", cmap="inferno", norm=self.cnorm,
                                    zorder=1, interpolation="antialiased",
                                    aspect="auto")
        if self.probes:
            c = np.array(self.probes)
            ax.plot(c[:, 0], c[:, 1], "o", ms=7, mfc="lime", mec="k", zorder=5)
            for k, (cx, cy) in enumerate(self.probes):
                self.probe_txt.append(ax.text(
                    cx, cy + 0.02 * (yl[1] - yl[0]), f"P{k + 1}", fontsize=7,
                    ha="center", va="bottom", zorder=6, color="white",
                    bbox=dict(fc="k", ec="none", alpha=0.5, pad=0.8)))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.set_title("Floor plan" if self.res is None else "")
        self.canvas.draw_idle()

    # Orient one simulation time-step of the gas field for display on the floor plan.
    def frame_image(self, i):
        along_x, flip = self.map
        row = self.res.field[i]
        if flip:
            row = row[::-1]
        return row[None, :] if along_x else row[:, None]

    # Draw the gas-temperature profile along the fire path and the probe time histories.
    def draw_history(self):
        axp, axh = self.axp, self.axh
        axp.clear()
        axh.clear()
        self.vline = self.prof_line = self.probe_marks = None
        for a in (axp, axh):
            a.grid(True, alpha=0.3)
            a.set_ylabel("Temperature (°C)")
        axp.set_xlabel("Distance from fire origin (m)")
        axh.set_xlabel("Time (min)")
        axp.set_title("Ceiling gas temperature along the fire path", fontsize=10)
        axh.set_title("Ceiling gas temperature at probe points", fontsize=10)
        r = self.res
        if r is None:
            axp.text(0.5, 0.5, "Press 'Run Simulation'", transform=axp.transAxes,
                     ha="center", va="center", color="0.5")
            axh.text(0.5, 0.5, "Press 'Run simulation' (place probes to see histories)",
                     transform=axh.transAxes, ha="center", va="center", color="0.5")
            self.canvas.draw_idle()
            return
        ymax = max(1300, r.m.T_nf_max + 100)
        cyc = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
        self.prof_line, = axp.plot(r.xs, r.field[0], "-", color="tab:red", lw=1.8)
        if self.probes:
            up = fs.path_coord(np.array(self.probes, float), self.rect, r.p["direction"])
            for k, u in enumerate(up):
                axp.axvline(u, color=cyc[k % len(cyc)], lw=0.8, ls="--", alpha=0.7)
            self.probe_marks, = axp.plot(up, r.Tp[0], "o", ms=5, color="k", zorder=5)
        axp.set_xlim(0, r.L)
        axp.set_ylim(0, ymax)
        tm = r.t / 60
        if self.probes:
            for k in range(r.Tp.shape[1]):
                axh.plot(tm, r.Tp[:, k], "-", color=cyc[k % len(cyc)], lw=1.4,
                         label=f"P{k + 1}")
            if r.Tp.shape[1] <= 12:
                axh.legend(ncol=3, fontsize=7, loc="upper right")
        else:
            axh.text(0.5, 0.5, "Place probe points to see time histories",
                     transform=axh.transAxes, ha="center", va="center", color="0.5")
        self.vline = axh.axvline(0, color="k", lw=1)
        axh.set_xlim(0, tm[-1])
        axh.set_ylim(0, ymax)
        self.canvas.draw_idle()

    # Update the floor-plan image, plot markers, labels, and clock for one simulation frame.
    def update_frame(self, i):
        r = self.res
        if r is None:
            return
        i = max(0, min(i, len(r.t) - 1))
        if self.im is not None:
            self.im.set_data(self.frame_image(i))
        for k, txt in enumerate(self.probe_txt):
            if k < r.Tp.shape[1]:
                txt.set_text(f"P{k + 1}\n{r.Tp[i, k]:.0f}°C")
        if self.vline is not None:
            self.vline.set_xdata([r.t[i] / 60] * 2)
        if self.prof_line is not None:
            self.prof_line.set_ydata(r.field[i])
        if self.probe_marks is not None:
            self.probe_marks.set_ydata(r.Tp[i])
        phase = ("burnt out" if r.Lb[i] <= 0 and i > 0 else
                 "growing" if r.xt[i] < r.L and r.Lb[i] < r.m.Lf - 1e-9 else
                 "travelling" if r.xt[i] < r.L else "decaying")
        self.ax.set_title(f"Ceiling gas temperature,  t = {r.t[i] / 60:.1f} min  "
                          f"({phase}, Q = {r.Lb[i] * r.W * r.m.Qpp / 1000:.1f} MW)",
                          fontsize=10)
        self.time_lbl.config(text=f"t = {r.t[i] / 60:.1f} / {r.t[-1] / 60:.0f} min")
        self.canvas.draw_idle()

# --------------------------------------------------------------------------
#  Travelling Fire Calculations
# --------------------------------------------------------------------------

    # Run the travelling-fire simulation using the current compartment, probes, and parameters.
    def run(self, keep_frame=False):
        if self.rect is None:
            messagebox.showinfo("Floor plan", "Define the compartment first (Rectangle…).")
            return
        p = self.get_params()
        if p is None:
            return
        frame = int(self.scale.get()) if keep_frame else 0
        self.playing = False
        self.play_btn.config(text="Play ⏵")
        self.res = fs.simulate(self.rect, self.probes, p)
        n = len(self.res.t)
        self.scale.config(to=n - 1)
        self.step = max(1, n // 400)
        self.draw_plan()
        self.draw_history()
        self.update_info()
        frame = min(frame, n - 1)
        self.scale.set(frame)
        self.update_frame(frame)
        r = self.res
        msg = f"Near-field temperature: {r.m.Tf:.0f} °C."
        msg += (f"  Fire duration {r.m.t_total / 60:.0f} min, "
                f"spread rate {r.m.s * 1000:.2f} mm/s.")
        self.status.set(msg)

    # Start or pause fire-field animation, running the simulation first when necessary.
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

    # Advance the fire animation and schedule the next playback update.
    def tick(self):
        if not self.playing or self.res is None:
            return
        i = int(self.scale.get()) + self.step
        if i >= len(self.res.t) - 1:
            i = len(self.res.t) - 1
            self.playing = False
            self.play_btn.config(text="Play ⏵")
        self.scale.set(i)
        self.update_frame(i)
        if self.playing:
            self.root.after(60, self.tick)

# --------------------------------------------------------------------------
#  Export Fire Model Temperature Data
# --------------------------------------------------------------------------

    # Export the gas-temperature time histories at all probe points to a CSV file.
    def export_csv(self):
        if self.res is None or not self.probes:
            messagebox.showinfo("Export", "Run a simulation with probe points first.")
            return
        fn = filedialog.asksaveasfilename(defaultextension=".csv",
                                          filetypes=[("CSV", "*.csv")],
                                          initialfile="probe_gas_temperatures.csv")
        if not fn:
            return
        r = self.res
        head = ["t_min"] + [f"P{k + 1}_gas_C(x={x:g};y={y:g})"
                            for k, (x, y) in enumerate(self.probes)]
        np.savetxt(fn, np.column_stack([r.t / 60, r.Tp]), delimiter=",",
                   header=",".join(head), comments="", fmt="%.3f")
        self.status.set(f"Saved {fn}")

    # Export the complete ceiling-gas temperature field over space and time to CSV.
    def export_field(self):
        if self.res is None:
            messagebox.showinfo("Export", "Run a simulation first.")
            return
        fn = filedialog.asksaveasfilename(defaultextension=".csv",
                                          filetypes=[("CSV", "*.csv")],
                                          initialfile="gas_temperature_field.csv")
        if not fn:
            return
        r = self.res
        head = "t_min\\x_m," + ",".join(f"{x:.3f}" for x in r.xs)
        np.savetxt(fn, np.column_stack([r.t / 60, r.field]), delimiter=",",
                   header=head, comments="", fmt="%.2f")
        self.status.set(f"Saved {fn}")

# --------------------------------------------------------------------------
#  Columns Tab GUI
# --------------------------------------------------------------------------

# (label, key) - values come from the presets
    DESIGN_FIELDS = [("Depth h (mm)", "h"),
                     ("Width b (mm)", "b"),
                     ("Web thickness t_w (mm)", "tw"),
                     ("Flange thickness t_f (mm)", "tf"),
                     ("Steel area A (cm²)", "A"),
                     ("Protection thickness d_p,eff (mm)", "dp"),
                     ("Conductivity λ_p (W/mK) *", "lam_p"),
                     ("Density ρ_p (kg/m³) *", "rho_p"),
                     ("Specific heat c_p (J/kgK) *", "c_p"),
                     ("Steel density ρ_a (kg/m³)", "rho_a")]
    
    ANALYSIS_FIELDS = [("Time step Δt (s, ≤ 30)", "dt", "5")]

    GRID_FIELDS = [("Spacing x (m)", "sx", "8"),
                   ("Spacing y (m)", "sy", "8"),
                   ("Offset x (m)", "ox", "0"),
                   ("Offset y (m)", "oy", "0")]

    # Create a vertically scrollable panel and attach mouse-wheel handling.
    def _scrollable(self, parent):
        canvas = tk.Canvas(parent, highlightthickness=0, width=340)
        sb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas, padding=6)

        # Update the scrollable canvas region when the inner frame changes size.
        def _conf(_e):
            canvas.configure(scrollregion=canvas.bbox("all"),
                             width=inner.winfo_reqwidth())
        inner.bind("<Configure>", _conf)
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="y")
        sb.pack(side="left", fill="y")

        # Scroll the inner panel in response to a mouse-wheel event.
        def _wheel(e):
            canvas.yview_scroll(-1 if (e.num == 4 or e.delta > 0) else 1, "units")

        # Bind platform-specific mouse-wheel events while the pointer is over the panel.
        def _on(_e):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                canvas.bind_all(seq, _wheel)

        # Remove the mouse-wheel bindings when the pointer leaves the panel.
        def _off(_e):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                canvas.unbind_all(seq)
        canvas.bind("<Enter>", _on)
        canvas.bind("<Leave>", _off)
        return inner

    # Build the Columns tab inputs, result plots, animation controls, and summary table.
    def build_columns_ui(self, tab):
        holder = ttk.Frame(tab)
        holder.pack(side="left", fill="y")
        left = self._scrollable(holder)
        right = ttk.Frame(tab)
        right.pack(side="right", fill="both", expand=True)
        self.cvars = {}
        bold = ("", 10, "bold")

        # 1. placement
        ttk.Label(left, text="1. Place columns", font=bold).pack(anchor="w")
        self.col_mode = tk.StringVar(value="select")
        for txt, val in [("Select column (click)", "select"),
                         ("Add column (click)", "add"),
                         ("Delete column (click)", "delete")]:
            ttk.Radiobutton(left, text=txt, variable=self.col_mode,
                            value=val).pack(anchor="w")
        row = ttk.Frame(left); row.pack(fill="x", pady=2)
        ttk.Label(row, text="Section depth h along").pack(side="left")
        self.col_orient = tk.StringVar(value="x")
        ttk.Combobox(row, textvariable=self.col_orient, values=["x", "y"], width=3,
                     state="readonly").pack(side="left", padx=4)
        grid = ttk.Frame(left); grid.pack(fill="x", pady=2)
        for i, (lab, key, dflt) in enumerate(self.GRID_FIELDS):
            ttk.Label(grid, text=lab).grid(row=i // 2, column=2 * (i % 2), sticky="w")
            self.cvars[key] = tk.StringVar(value=dflt)
            ttk.Entry(grid, textvariable=self.cvars[key], width=6).grid(
                row=i // 2, column=2 * (i % 2) + 1, padx=(2, 8))
        row = ttk.Frame(left); row.pack(fill="x", pady=2)
        ttk.Button(row, text="Place grid (replace)",
                   command=self.col_place_grid).pack(side="left")
        ttk.Button(row, text="Clear columns",
                   command=self.col_clear).pack(side="left", padx=4)
        ttk.Button(row, text="Undo",
                   command=self.col_undo).pack(side="left")

        # 2. design
        ttk.Separator(left).pack(fill="x", pady=6)
        ttk.Label(left, text="2. Protected steel design", font=bold).pack(anchor="w")
        ttk.Label(left, text="Default design:").pack(anchor="w")
        self.col_preset = tk.StringVar(value=next(iter(cr.PRESETS)))
        cb = ttk.Combobox(left, textvariable=self.col_preset, state="readonly",
                          values=list(cr.PRESETS) + ["Custom"], width=46)
        cb.pack(anchor="w", fill="x")
        cb.bind("<<ComboboxSelected>>", lambda _e: self.col_load_preset())
        grid = ttk.Frame(left); grid.pack(fill="x", pady=2)
        self.col_shape = tk.StringVar(value=cr.SHAPES[0])
        self.col_prot = tk.StringVar(value=cr.PROTECTIONS[1])
        self.col_mat = tk.StringVar(value=cr.MATERIALS[0])
        for i, (lab, var, vals, w) in enumerate([
                ("Section shape", self.col_shape, cr.SHAPES, 20),
                ("Protection", self.col_prot, cr.PROTECTIONS, 20),
                ("Insulation material", self.col_mat, cr.MATERIALS, 30)]):
            ttk.Label(grid, text=lab).grid(row=i, column=0, sticky="w")
            c = ttk.Combobox(grid, textvariable=var, values=vals,
                             state="readonly", width=w)
            c.grid(row=i, column=1, sticky="w", padx=4)
            c.bind("<<ComboboxSelected>>", lambda _e: self.col_design_info())
        self.col_prop_entries, self.col_geom_entries = {}, {}
        for i, (lab, key) in enumerate(self.DESIGN_FIELDS, start=3):
            ttk.Label(grid, text=lab).grid(row=i, column=0, sticky="w")
            self.cvars[key] = tk.StringVar()
            e = ttk.Entry(grid, textvariable=self.cvars[key], width=9)
            e.grid(row=i, column=1, sticky="w", padx=4)
            if key in ("lam_p", "rho_p", "c_p"):
                self.col_prop_entries[key] = e
            if key in ("b", "tw", "tf"):
                self.col_geom_entries[key] = e
            e.bind("<Return>", lambda _e: self.col_design_info())
            e.bind("<FocusOut>", lambda _e: self.col_design_info())
        ttk.Label(left, text="Each section is exposed on the four faces of its "
                  "h x b box; Ap/V per face follows EN 1993-1-2 Table 4.3.",
                  wraplength=330, foreground="#555").pack(anchor="w")
        ttk.Label(left, text="* used by the 'Constant' material only; the"
                  "paper's rock wool and intumescent models are temperature dependent.",
                  wraplength=330, foreground="#555").pack(anchor="w")
        row = ttk.Frame(left); row.pack(fill="x", pady=2)
        ttk.Button(row, text="Apply to selected",
                   command=lambda: self.col_apply_design(False)).pack(side="left")
        ttk.Button(row, text="Apply to all",
                   command=lambda: self.col_apply_design(True)).pack(side="left", padx=4)

        # 3. analysis
        ttk.Separator(left).pack(fill="x", pady=6)
        ttk.Label(left, text="3. Analysis", font=bold).pack(anchor="w")
        grid = ttk.Frame(left); grid.pack(fill="x")
        for i, (lab, key, dflt) in enumerate(self.ANALYSIS_FIELDS):
            ttk.Label(grid, text=lab).grid(row=i, column=0, sticky="w")
            self.cvars[key] = tk.StringVar(value=dflt)
            e = ttk.Entry(grid, textvariable=self.cvars[key], width=8)
            e.grid(row=i, column=1, sticky="w", padx=4)
            e.bind("<Return>", lambda _e: self.col_design_info())
        self.col_walls = tk.BooleanVar(value=True)
        ttk.Checkbutton(left, text="Faces against compartment walls unexposed",
                        variable=self.col_walls).pack(anchor="w")
        ttk.Button(left, text="▶ Calculate column temperatures",
                   command=self.col_calculate).pack(fill="x", pady=(6, 1))
        ttk.Button(left, text="Export column histories (CSV)",
                   command=self.col_export_histories).pack(fill="x", pady=1)
        ttk.Button(left, text="Export column summary (CSV)",
                   command=self.col_export_summary).pack(fill="x", pady=1)

        # right: plan + histories, results table below
        self.cfig = Figure(figsize=(12, 5.0))
        self.cax_plan = self.cfig.add_axes([0.05, 0.24, 0.44, 0.70])
        self.cax_cb = self.cfig.add_axes([0.08, 0.09, 0.38, 0.03])
        self.cax_s = self.cfig.add_axes([0.58, 0.58, 0.40, 0.36])
        self.cax_g = self.cfig.add_axes([0.58, 0.09, 0.40, 0.36])
        self.ccnorm = Normalize(20, 700)
        self.ccbar = self.cfig.colorbar(ScalarMappable(self.ccnorm, cmap="hot"),
                                        cax=self.cax_cb, orientation="horizontal",
                                        label="Peak steel temperature (°C)")
        
        # animation: the fire (inferno) gets its own colour bar beside the steel
        self.cax_gcb = self.cfig.add_axes([0.28, 0.09, 0.20, 0.03])
        self.cgnorm = Normalize(20, 1200)
        self.cgbar = self.cfig.colorbar(ScalarMappable(self.cgnorm, cmap="inferno"),
                                        cax=self.cax_gcb, orientation="horizontal",
                                        label="Ceiling gas (°C)")
        self.cax_gcb.set_visible(False)
        # pack the bottom widgets first so the plot never squeezes them out
        self.col_status = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.col_status).pack(side="bottom", anchor="w")
        tf = ttk.Frame(right); tf.pack(side="bottom", fill="x")
        self.ccanvas = FigureCanvasTkAgg(self.cfig, master=right)
        self.ctoolbar = NavigationToolbar2Tk(self.ccanvas, right, pack_toolbar=False)
        self.ctoolbar.pack(side="bottom", fill="x")
        bar = ttk.Frame(right); bar.pack(side="bottom", fill="x")
        self.col_play_btn = ttk.Button(bar, text="Play ⏵", width=8,
                                       command=self.col_toggle_play)
        self.col_play_btn.pack(side="left", padx=4)
        self.col_hide_btn = ttk.Button(bar, text="Hide animation", width=15,
                                       command=self.col_hide_anim, state="disabled")
        self.col_hide_btn.pack(side="left")
        self.col_scale = tk.Scale(bar, from_=0, to=1, orient="horizontal",
                                  showvalue=False,
                                  command=lambda v: self.col_on_scale(int(float(v))))
        self.col_scale.pack(side="left", fill="x", expand=True, padx=4)
        self.col_time_lbl = ttk.Label(bar, text="", width=22)
        self.col_time_lbl.pack(side="left", padx=4)
        self.ccanvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        cols = [("id", "Column", 55), ("xy", "x, y (m)", 85), ("or", "h along", 55),
                ("design", "Design", 260), ("exp", "Exposed faces", 95),
                ("apv", "Ap/V (1/m)", 75), ("gas", "Max gas (°C)", 85),
                ("tmax", "Max steel (°C)", 95), ("tat", "at (min)", 65),
                ("teq", "ISO t-equiv (min)", 110)]
        self.ctree = ttk.Treeview(tf, columns=[c[0] for c in cols], show="headings",
                                  height=7, selectmode="extended")
        for key, head, wdt in cols:
            self.ctree.heading(key, text=head)
            self.ctree.column(key, width=wdt, anchor="w" if key == "design" else "center",
                              stretch=key == "design")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.ctree.yview)
        self.ctree.configure(yscrollcommand=sb.set)
        self.ctree.pack(side="left", fill="x", expand=True)
        sb.pack(side="left", fill="y")
        self.ctree.bind("<<TreeviewSelect>>", self.col_on_tree_select)
        self.ccanvas.mpl_connect("button_press_event", self.col_on_press)
        self.col_load_preset()

# --------------------------------------------------------------------------
#  Column Design Inputs
# --------------------------------------------------------------------------

    # Load the selected column-design preset into the input fields.
    def col_load_preset(self):
        name = self.col_preset.get()
        if name in cr.PRESETS:
            d = cr.PRESETS[name]
            self.col_shape.set(d["shape"])
            self.col_prot.set(d["protection"])
            self.col_mat.set(d["material"])
            for _, key in self.DESIGN_FIELDS:
                self.cvars[key].set(f"{d[key]:.4g}")
        self.col_design_info()

    # Parse the column geometry and protection inputs into a ColumnDesign object.
    def col_read_design(self, quiet=False):
        try:
            v = {key: float(self.cvars[key].get()) for _, key in self.DESIGN_FIELDS}
            v["material"] = self.col_mat.get()
            v["shape"], v["protection"] = self.col_shape.get(), self.col_prot.get()
            name = self.col_preset.get()
            ref = cr.PRESETS.get(name)
            same = ref is not None and all(
                v[k] == ref[k] if isinstance(ref[k], str)
                else abs(v[k] - ref[k]) <= 1e-3 * max(1.0, abs(ref[k]))
                for k in cr.DESIGN_KEYS)
            return cr.ColumnDesign(name=name if same else "Custom", **v)
        except ValueError as e:
            if not quiet:
                messagebox.showerror("Column design", f"Check the design inputs.\n{e}")
            return None

    # Enable applicable design inputs and identify when the current design is custom.
    def col_design_info(self):
        if hasattr(self, "col_prop_entries"):
            const = self.col_mat.get() == cr.MATERIALS[0]
            for e in self.col_prop_entries.values():
                e.configure(state="normal" if const else "disabled")
            # b, tw, tf only where the section uses them
            used = {cr.SHAPES[0]: ("b", "tw", "tf"), cr.SHAPES[1]: ("b",)}[self.col_shape.get()]
            for k, e in self.col_geom_entries.items():
                e.configure(state="normal" if k in used else "disabled")
        d = self.col_read_design(quiet=True)
        if d is not None and d.name == "Custom" and self.col_preset.get() != "Custom":
            self.col_preset.set("Custom")

    # Read and validate the column-analysis time step and wall-exposure setting.
    def col_analysis_params(self):
        try:
            cp = {k: float(self.cvars[k].get()) for _, k, _ in self.ANALYSIS_FIELDS}
        except ValueError:
            messagebox.showerror("Analysis", "Analysis inputs must be numbers.")
            return None
        if not 0 < cp["dt"] <= 30:
            messagebox.showerror("Analysis", "Need 0 < Δt ≤ 30 s (EN 1993-1-2 "
                                             "4.2.5.2(3)).")
            return None
        cp["walls"] = self.col_walls.get()
        return cp

    # ---------- placing ----------
    # Return the compartment and fire-input signature associated with column results.
    def col_signature(self):
        p = self.get_params(quiet=True)
        return None if p is None or self.rect is None else (
            self.rect, tuple(sorted(p.items())))

    # Remove out-of-compartment columns, discard stale results, and redraw the Columns tab.
    def col_refresh(self, fit=False):
        if self.rect is not None:
            keep = [c for c in self.columns if self.inside(c.x, c.y)]
            if len(keep) != len(self.columns):
                self.columns, self.col_res = keep, None
        if self.col_res is not None and self.col_res.sig != self.col_signature():
            self.col_res = None
            self.col_status.set("Fire or compartment changed - recalculate the columns.")
        self.col_sel = [k for k in self.col_sel if k < len(self.columns)]
        self.col_draw_all(fit)

    # Invalidate the current column analysis and refresh the column display.
    def col_changed(self):
        self.col_res = None
        self.col_refresh()

    # Save a snapshot of the current column list for the Undo command.
    def col_push(self):
        self.col_hist.append([SimpleNamespace(**vars(c)) for c in self.columns])
        del self.col_hist[:-50]

    # Restore the most recently saved column layout from the undo history.
    def col_undo(self):
        if not self.col_hist:
            self.col_status.set("Nothing to undo.")
            return
        self.columns = self.col_hist.pop()
        self.col_sel = []
        self.col_changed()
        self.col_status.set(f"Undone: {len(self.columns)} column(s).")

    # Create a column record at the given coordinates using the selected orientation and design.
    def col_new(self, x, y, design):
        return SimpleNamespace(x=float(x), y=float(y), orient=self.col_orient.get(),
                               design=design)

    # Replace the current column layout with positions generated from grid spacing and offsets.
    def col_place_grid(self, quiet=False):
        if self.rect is None:
            if not quiet:
                messagebox.showinfo("Grid", "Define the compartment first (Fire tab).")
            return
        try:
            g = {k: float(self.cvars[k].get()) for _, k, _ in self.GRID_FIELDS}
            pos = cr.grid_positions(self.rect, g["sx"], g["sy"], g["ox"], g["oy"])
        except ValueError as e:
            messagebox.showerror("Grid", f"Check the grid inputs.\n{e}")
            return
        d = self.col_read_design(quiet)
        if d is None:
            return
        if not quiet:
            self.col_push()
        self.columns = [self.col_new(x, y, d) for x, y in pos]
        self.col_sel = []
        self.col_changed()
        self.col_status.set(f"Placed {len(pos)} columns on a "
                            f"{g['sx']:g} × {g['sy']:g} m grid.")

    # Remove all placed columns while preserving the previous layout for Undo.
    def col_clear(self):
        if self.columns:
            self.col_push()
        self.columns, self.col_sel = [], []
        self.col_changed()

    # Apply the current column design and orientation to selected columns or to all columns.
    def col_apply_design(self, to_all):
        d = self.col_read_design()
        if d is None:
            return
        idx = list(range(len(self.columns))) if to_all else list(self.col_sel)
        if not idx:
            messagebox.showinfo("Design", "Select columns first (table or click).")
            return
        self.col_push()
        for k in idx:
            self.columns[k].design = d
            self.columns[k].orient = self.col_orient.get()
        self.col_changed()
        self.col_status.set(f"Applied '{d.name}' to {len(idx)} column(s).")

    # Return the index of the column nearest to the supplied floor-plan coordinate.
    def col_nearest(self, x, y):
        if not self.columns:
            return None
        c = np.array([(q.x, q.y) for q in self.columns])
        return int(np.argmin(np.hypot(c[:, 0] - x, c[:, 1] - y)))

    # Check whether a click is inside or just outside the compartment boundary.
    def col_in_plan(self, x, y):
        if self.rect is None or x is None:
            return False
        x0, y0, x1, y1 = self.rect
        tol = 0.02 * max(x1 - x0, y1 - y0)
        return x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol

    # Clear column selection in the table and floor plan, then refresh the plots.
    def col_deselect(self):
        if self.col_sel or self.ctree.selection():
            self.ctree.selection_remove(*self.ctree.selection())
            self.col_sel = []
            self.col_draw_plan()
            self.col_draw_history()

    # Handle Columns-tab clicks according to the active select, add, or delete mode.
    def col_on_press(self, ev):
        if ev.button != 1 or self.ctoolbar.mode != "":
            return
        if ev.inaxes is not self.cax_plan or not self.col_in_plan(ev.xdata, ev.ydata):
            self.col_deselect()             # click outside the floor plan
            return
        mode = self.col_mode.get()
        if mode == "select":
            k = self.col_nearest(ev.xdata, ev.ydata)
            if k is not None:
                self.ctree.selection_set([str(k)])
                self.ctree.see(str(k))
        elif mode == "add":
            x, y = self.snapped(ev.xdata, ev.ydata)
            x0, y0, x1, y1 = self.rect
            x, y = min(max(x, x0), x1), min(max(y, y0), y1)
            d = self.col_read_design()
            if d is None:
                return
            self.col_push()
            self.columns.append(self.col_new(x, y, d))
            self.col_changed()
        elif mode == "delete":
            k = self.col_nearest(ev.xdata, ev.ydata)
            if k is not None:
                self.col_push()
                self.columns.pop(k)
                self.col_sel = []
                self.col_changed()

    # Synchronise the selected table rows with the floor-plan highlights and history plots.
    def col_on_tree_select(self, _ev=None):
        sel = sorted(int(i) for i in self.ctree.selection())
        if sel == self.col_sel:
            return
        self.col_sel = sel
        self.col_draw_plan()
        self.col_draw_history()

# --------------------------------------------------------------------------
#  Column Response Calculations
# --------------------------------------------------------------------------

    # Validate inputs and calculate protected-steel, unprotected-steel, and gas histories for each column.
    def col_calculate(self):
        if self.rect is None:
            messagebox.showinfo("Columns", "Define the compartment first (Fire tab).")
            return
        if not self.columns:
            messagebox.showinfo("Columns", "Place some columns first.")
            return
        p, cp = self.get_params(), self.col_analysis_params()
        if p is None or cp is None:
            return
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            res = cr.simulate_columns(self.rect, self.columns, p, cp)
        except (ValueError, MemoryError) as e:
            messagebox.showerror("Columns", str(e))
            return
        finally:
            self.root.config(cursor="")
        res.sig = self.col_signature()
        self.col_res = res
        self.col_draw_all()
        k = int(np.argmax(res.Tmax))
        self.col_status.set(
            f"{len(self.columns)} columns, Δt = {res.dt:g} s.  Hottest: C{k + 1} "
            f"{res.Tmax[k]:.0f} °C at {res.t_max[k]:.0f} min.")

# --------------------------------------------------------------------------
#  Plot Column Views
# --------------------------------------------------------------------------

    # Refresh the column summary table, floor-plan view, and temperature-history plots.
    def col_draw_all(self, fit=False):
        if self.col_res is None and self.col_anim_on:
            self.col_hide_anim(redraw=False)
        self.col_fill_table()
        self.col_draw_plan(fit)
        self.col_draw_history()

    # Populate the column table with locations, designs, exposure faces, and calculated results.
    def col_fill_table(self):
        tr = self.ctree
        tr.delete(*tr.get_children())
        r = self.col_res
        for k, c in enumerate(self.columns):
            vals = [f"C{k + 1}", f"{c.x:g}, {c.y:g}", c.orient, c.design.name]
            if r is not None:
                exp = ",".join(f for f, e in zip(cr.FACES, r.exposed[k]) if e) or "none"
                vals += [exp, f"{r.ApV[k].sum():.0f}", f"{r.gas_max[k]:.0f}",
                         f"{r.Tmax[k]:.0f}", f"{r.t_max[k]:.0f}",
                         "> 360" if np.isnan(r.t_eq[k]) else f"{r.t_eq[k]:.0f}"]
            else:
                vals += [""] * 6
            tr.insert("", "end", iid=str(k), values=vals)
        if self.col_sel:
            tr.selection_set([str(k) for k in self.col_sel])

    # Draw the compartment and columns, showing peak temperatures or the gas-field animation.
    def col_draw_plan(self, fit=False):
        ax = self.cax_plan
        xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.clear()
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        if fit or xl == (0.0, 1.0):
            if self.rect is not None:
                x0, y0, x1, y1 = self.rect
                mg = 0.08 * max(x1 - x0, y1 - y0, 5)
                xl, yl = (x0 - mg, x1 + mg), (y0 - mg, y1 + mg)
            else:
                xl, yl = (-2, 42), (-2, 26)
        r = self.col_res
        if self.rect is not None:
            x0, y0, x1, y1 = self.rect
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                   ec="k", lw=2, zorder=5))
        anim = self.col_anim_on and r is not None
        self.col_im = self.col_scat = None
        self.col_labels = []
        self.col_layout_cbars(anim)
        if anim:
            a = self.col_anim_data()           # (a new result needs new frames)
            self.col_frame = min(self.col_frame, len(a.idx) - 1)
            self.col_scale.config(to=len(a.idx) - 1)
            self.cgnorm.vmin, self.cgnorm.vmax = r.m.T_inf, r.m.T_nf_max
            self.cgbar.update_normal(self.cgbar.mappable)
            x0, y0, x1, y1 = self.rect
            h = 0.5 * r.m.L / (len(a.xs) - 1)
            ext = ((x0 - h, x1 + h, y0, y1) if a.map[0]
                   else (x0, x1, y0 - h, y1 + h))
            self.col_im = ax.imshow(self.col_frame_image(0), extent=ext,
                                    origin="lower", cmap="inferno", norm=self.cgnorm,
                                    zorder=1, interpolation="antialiased",
                                    aspect="auto")
        if self.columns:
            xy = np.array([(c.x, c.y) for c in self.columns])
            if r is not None:
                vmax = max(r.p["T_amb"] + 100.0, float(r.Tmax.max()))
                self.ccnorm.vmin, self.ccnorm.vmax = r.p["T_amb"], vmax
                fc = self.ccbar.mappable.cmap(self.ccnorm(r.Tmax))
            else:
                fc = "0.75"
            self.ccbar.update_normal(self.ccbar.mappable)
            sel_ec = "lime"
            ec = [sel_ec if k in self.col_sel else ("w" if anim else "k")
                  for k in range(len(xy))]
            lw = [2.2 if k in self.col_sel else (0.8 if anim else 0.8)
                  for k in range(len(xy))]
            if anim:   # black ring outside the white edge: visible on any colour
                ax.scatter(xy[:, 0], xy[:, 1], s=110, marker="s", c="k",
                           linewidths=0, zorder=4.9)
            self.col_scat = ax.scatter(xy[:, 0], xy[:, 1], s=70 if anim else 70,
                                       marker="s", c=fc, edgecolors=ec,
                                       linewidths=lw, zorder=5)
            for k, c in enumerate(self.columns):
                lab = f"C{k + 1}" + (f"\n{r.Tmax[k]:.0f}°C" if r is not None else "")
                self.col_labels.append(ax.text(
                    c.x, c.y + 0.025 * (yl[1] - yl[0]), lab, fontsize=6,
                    ha="center", va="bottom", zorder=7, color="white",
                    bbox=dict(fc="k", ec="none", alpha=0.6, pad=0.6)))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.set_title("Columns (click to add / delete / select)" if r is None else
                     "Peak protected steel temperature",
                     fontsize=10)
        if anim:
            self.col_update_frame(self.col_frame, draw=False)
        self.ccanvas.draw_idle()

    # Adjust the steel and gas colour-bar positions and labels for static or animated views.
    def col_layout_cbars(self, anim):
        if anim:
            self.cax_cb.set_position([0.05, 0.09, 0.20, 0.03])
            self.ccbar.set_label("Protected steel (°C)")
        else:
            self.cax_cb.set_position([0.08, 0.09, 0.38, 0.03])
            self.ccbar.set_label("Peak steel temperature (°C)")
        self.cax_gcb.set_visible(anim)

    # Prepare and cache downsampled animation frames for the gas field used with column results.
    def col_anim_data(self):
        r = self.col_res
        if getattr(r, "anim", None) is None:
            n = len(r.t)
            idx = np.unique(np.r_[np.arange(0, n, max(1, n // 400)), n - 1])
            xs = fs.space_grid(r.m)
            d = r.p["direction"]
            r.anim = SimpleNamespace(idx=idx, xs=xs,
                                     field=r.m.field(xs, r.t[idx]).astype(np.float32),
                                     map=(d in ("+x", "-x"), d in ("-x", "-y")))
        return r.anim

    # Orient a cached gas-field animation frame for display on the column floor plan.
    def col_frame_image(self, i):
        a = self.col_res.anim
        row = a.field[i]
        if a.map[1]:
            row = row[::-1]
        return row[None, :] if a.map[0] else row[:, None]

    # Switch to the animated column view when valid calculation results are available.
    def col_show_anim(self):
        if self.col_res is None:
            return False
        a = self.col_anim_data()
        if not self.col_anim_on:
            self.col_anim_on = True
            self.col_frame = min(self.col_frame, len(a.idx) - 1)
            self.col_scale.config(to=len(a.idx) - 1)
            self.col_scale.set(self.col_frame)
            self.col_hide_btn.config(state="normal")
            self.col_draw_plan()
            self.col_draw_history()
        return True

    # Stop column playback and restore the static peak-temperature view.
    def col_hide_anim(self, redraw=True):
        self.col_playing = False
        self.col_play_btn.config(text="Play ⏵")
        self.col_anim_on = False
        self.col_hide_btn.config(state="disabled")
        self.col_time_lbl.config(text="")
        if redraw:
            self.col_draw_plan()
            self.col_draw_history()

    # Start or pause column-temperature animation, calculating results first if required.
    def col_toggle_play(self):
        if self.col_res is None:
            self.col_calculate()
            if self.col_res is None:
                return
        self.col_show_anim()
        self.col_playing = not self.col_playing
        self.col_play_btn.config(text="Pause ⏸" if self.col_playing else "Play ⏵")
        if self.col_playing:
            if self.col_frame >= len(self.col_res.anim.idx) - 1:
                self.col_frame = 0
            self.col_tick()

    # Advance the column animation by one frame and schedule the next update.
    def col_tick(self):
        if not self.col_playing or not self.col_anim_on or self.col_res is None:
            return
        last = len(self.col_res.anim.idx) - 1
        i = min(self.col_frame + 1, last)
        if i >= last:
            self.col_playing = False
            self.col_play_btn.config(text="Play ⏵")
        self.col_scale.set(i)
        self.col_update_frame(i)
        if self.col_playing:
            self.root.after(60, self.col_tick)

    # Handle movement of the column-animation slider and display the selected time.
    def col_on_scale(self, i):
        if self.col_res is None or i == self.col_frame:
            return
        if not self.col_anim_on:
            self.col_frame = i
            self.col_show_anim()
        else:
            self.col_update_frame(i)

    # Update column colours, temperature labels, plot cursors, and time display for one frame.
    def col_update_frame(self, i, draw=True):
        r = self.col_res
        if r is None or not self.col_anim_on:
            return
        a = r.anim
        i = max(0, min(int(i), len(a.idx) - 1))
        self.col_frame = i
        k = a.idx[i]
        T = r.steel[k]
        if self.col_im is not None:
            self.col_im.set_data(self.col_frame_image(i))
        if self.col_scat is not None:
            self.col_scat.set_facecolor(self.ccbar.mappable.cmap(self.ccnorm(T)))
        for n_, txt in enumerate(self.col_labels):
            txt.set_text(f"C{n_ + 1}\n{T[n_]:.0f}°C")
        for vl in getattr(self, "col_vlines", []):
            vl.set_xdata([r.t[k] / 60] * 2)
        hot = int(np.argmax(T))
        self.cax_plan.set_title(
            f"Protected steel temperature,  t = {r.t[k] / 60:.1f} min  "
            f"(hottest C{hot + 1} {T[hot]:.0f} °C)", fontsize=10)
        self.col_time_lbl.config(text=f"t = {r.t[k] / 60:.1f} / {r.t[-1] / 60:.0f} min")
        if draw:
            self.ccanvas.draw_idle()

    # Return the hottest and coolest column indices based on peak protected-steel temperature.
    def col_extremes(self):
        T = self.col_res.Tmax
        hot, cold = int(np.argmax(T)), int(np.argmin(T))
        if T[hot] - T[cold] < 0.5:          # all the same
            cold = hot
        return hot, cold

    # Calculate ceiling-gas temperature histories at the centres of the specified columns.
    def col_centre_gas(self, ks):
        r = self.col_res
        xy = np.array([(self.columns[k].x, self.columns[k].y) for k in ks], float)
        u = fs.path_coord(xy, self.rect, r.p["direction"])
        return r.m.field(u, r.t)                       # (len(t), len(ks))

    # Plot centre-gas and protected-steel histories for the hottest and coolest columns.
    def col_plot_extremes(self, axg, hot, cold):
        r = self.col_res
        tm = r.t / 60
        ks = [hot] if cold == hot else [hot, cold]
        Tc = self.col_centre_gas(ks)
        sets = (("-", "navy", "darkred"), ("--", "tab:blue", "tab:red"))
        for n_, k in enumerate(ks):
            ls, gc, sc = sets[n_]
            axg.plot(tm, Tc[:, n_], ls, color=gc, lw=1.2,
                     label=f"C{k + 1} gas at centre")
            axg.plot(tm, r.steel[:, k], ls, color=sc, lw=1.2,
                     label=f"C{k + 1} protected steel (peak {r.Tmax[k]:.0f} °C)")
        return (f"C{hot + 1} (hottest)"
                + (f" and C{cold + 1} (coolest)" if cold != hot else "")
                + " peak steel temperature")

    # Draw steel-temperature histories and either selected-column face exposure or overall extremes.
    def col_draw_history(self):
        self.col_vlines = []
        axs, axg = self.cax_s, self.cax_g
        axs.clear()
        axg.clear()
        for a in (axs, axg):
            a.grid(True, alpha=0.3)
            a.set_ylabel("Temperature (°C)")
        axs.set_xlabel("Time (min)")
        axg.set_xlabel("Time (min)")
        axs.set_title("Protected steel temperature",
                      fontsize=10)
        r = self.col_res
        if r is None:
            for a, msg in ((axs, "Press 'Calculate column temperatures'"),
                           (axg, "Press 'Calculate column temperatures'")):
                a.text(0.5, 0.5, msg, transform=a.transAxes, ha="center",
                       va="center", color="0.5")
            axg.set_title("Hottest and coldest peak steel temperature", fontsize=10)
            self.ccanvas.draw_idle()
            return
        tm = r.t / 60
        cyc = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
        show = self.col_sel or list(range(len(self.columns)))
        for n_, k in enumerate(show):
            axs.plot(tm, r.steel[:, k], "-", lw=1.3, color=cyc[n_ % len(cyc)],
                     label=f"C{k + 1}")
        j = show[0] if self.col_sel else int(np.argmax(r.Tmax))
        if len(show) <= 3:
            m = r.t_iso <= r.t[-1]
            axs.plot(r.t_iso[m] / 60, r.iso[j][m], "--", color="0.5", lw=1,
                     label=f"C{j + 1} in ISO 834")
        if len(show) <= 12:
            axs.legend(ncol=3, fontsize=7, loc="upper right")
        axs.set_xlim(0, tm[-1])
        axs.set_ylim(0, float(r.steel[:, show].max()) * 1.15 + 20)
        if self.col_sel:
            colors = ("tab:red", "tab:orange", "tab:blue", "tab:cyan")
            for f, face in enumerate(cr.FACES):
                if r.exposed[j, f]:
                    axg.plot(tm, r.Tg[:, j, f], "-", color=colors[f], lw=1.1,
                             label=f"face {face}")
                else:
                    axg.plot(tm, r.Tg[:, j, f], ":", color="0.6", lw=1,
                             label=f"face {face} (unexposed)")
            axg.plot(tm, r.unprot[:, j], "--", color="0.4", lw=1.1,
                     label="unprotected steel")
            axg.plot(tm, r.steel[:, j], "-", color="tab:purple", lw=1.4,
                     label="protected steel")
            nm = self.columns[j].design.name
            title = (f"Gas exposure at the faces of C{j + 1} "
                     f"({nm if len(nm) <= 30 else nm[:29] + '…'})")
        else:
            # nothing selected: the hottest and the coolest column by protected
            # steel temperature (now while animating, the peak otherwise)
            self.col_pair = self.col_extremes()
            title = self.col_plot_extremes(axg, *self.col_pair)
        axg.set_xlim(0, tm[-1])
        axg.set_ylim(0, max(1300, r.m.T_nf_max + 100))
        axg.legend(ncol=2, fontsize=6, loc="best")
        axg.set_title(title, fontsize=10)
        if self.col_anim_on:
            t_now = r.t[r.anim.idx[self.col_frame]] / 60
            self.col_vlines = [a.axvline(t_now, color="k", lw=1)
                               for a in (axs, axg)]
        self.ccanvas.draw_idle()

# --------------------------------------------------------------------------
#  Export Column Response Data
# --------------------------------------------------------------------------

    # Prompt for a filename and export the calculated column temperature histories.
    def col_export_histories(self):
        r = self.col_res
        if r is None:
            messagebox.showinfo("Export", "Calculate the column temperatures first.")
            return
        fn = filedialog.asksaveasfilename(defaultextension=".csv",
                                          filetypes=[("CSV", "*.csv")],
                                          initialfile="column_temperatures.csv")
        if not fn:
            return
        self.col_write_histories(fn)
        self.col_status.set(f"Saved {fn}")

    # Write protected-steel, unprotected-steel, and face-gas histories to a CSV file.
    def col_write_histories(self, fn):
        r = self.col_res
        head, data = ["t_min"], [r.t / 60]
        for k, c in enumerate(self.columns):
            head.append(f"C{k + 1}_steel_C(x={c.x:g};y={c.y:g})")
            data.append(r.steel[:, k])
        for k in range(len(self.columns)):
            for f, face in enumerate(cr.FACES):
                head.append(f"C{k + 1}_gas_face{face}_C")
                data.append(r.Tg[:, k, f])
            head.append(f"C{k + 1}_unprotected_steel_C")
            data.append(r.unprot[:, k])
        np.savetxt(fn, np.column_stack(data), delimiter=",", header=",".join(head),
                   comments="", fmt="%.2f")

    # Prompt for a filename and export the calculated column design and result summary.
    def col_export_summary(self):
        if self.col_res is None:
            messagebox.showinfo("Export", "Calculate the column temperatures first.")
            return
        fn = filedialog.asksaveasfilename(defaultextension=".csv",
                                          filetypes=[("CSV", "*.csv")],
                                          initialfile="column_summary.csv")
        if not fn:
            return
        self.col_write_summary(fn)
        self.col_status.set(f"Saved {fn}")

    # Write column design properties, exposure factors, and peak results to a CSV summary.
    def col_write_summary(self, fn):
        r = self.col_res
        head = (["column", "x_m", "y_m", "h_along", "design"] + list(cr.DESIGN_KEYS)
                + [f"ApV_face{f}" for f in cr.FACES]
                + [f"AmV_face{f}_unprotected" for f in cr.FACES]
                + ["ApV_total_exposed", "gas_max_C", "steel_max_C",
                   "t_at_max_min", "unprotected_steel_max_C",
                   "ISO834_t_equiv_min"])
        with open(fn, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            for k, c in enumerate(self.columns):
                d = c.design.to_dict()
                w.writerow([f"C{k + 1}", c.x, c.y, c.orient, c.design.name]
                           + [d[key] for key in cr.DESIGN_KEYS]
                           + [f"{v:.2f}" for v in r.ApV[k]]
                           + [f"{v:.2f}" for v in r.AmV[k]]
                           + [f"{r.ApV[k].sum():.2f}", f"{r.gas_max[k]:.1f}",
                              f"{r.Tmax[k]:.1f}", f"{r.t_max[k]:.1f}",
                              f"{r.unprot[:, k].max():.1f}",
                              "" if np.isnan(r.t_eq[k]) else f"{r.t_eq[k]:.1f}"])


# Create the Tkinter root window, initialise the simulator, and start the GUI event loop.
def main():
    root = tk.Tk()
    root.geometry("1920x1080")
    App(root)
    root.mainloop()

if __name__ == "__main__":
    main()