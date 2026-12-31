import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from matplotlib.widgets import Slider

antenna_angles = np.deg2rad([0, 90, 180, 270])
radius = 1
antenna_positions = np.stack([radius * np.cos(antenna_angles), radius * np.sin(antenna_angles)], axis=1)

def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi # wraps angles to the interval [-pi, pi]

class Direction_finder:
    def __init__(self, wavelength = 4.0, bearing_in_deg = 20.0, noise_in_deg = 5.0, smoothing = 0.2, seed = None):
        self.wavelength = wavelength
        self.bearing = np.deg2rad(bearing_in_deg)
        self.noise = np.deg2rad(noise_in_deg)
        self.smoothing = smoothing
        self.rng = np.random.default_rng(seed)
        self.carrier_phase = self.rng.uniform(0, 2*np.pi) # generates a random carrier phase [0, 2pi]
        self.reset()

    def reset(self):
        self.idx = 0 # antenna index
        self.measurements = []
        self.antennas = [] # antenna indeces associated with the measurements
        self.demod = []
        self.c = None

    def set_bearing(self, new_bearing_in_deg):
        self.bearing = np.deg2rad(new_bearing_in_deg)
        self.reset()

    def step(self):
        k = 2 * np.pi / self.wavelength # wavenumber
        u = np.array([np.cos(self.bearing), np.sin(self.bearing)]) # unit vector pointing at the source
        measured_phase = k * antenna_positions[self.idx] @ u + self.carrier_phase + self.rng.normal(0, self.noise) # simulates the phase that a real df would measure
        self.measurements.append(measured_phase)
        self.antennas.append(self.idx)

        d = np.nan
        if len(self.measurements) >= 4:
            latest_measurements = np.array(self.measurements[-4:])
            latest_antennas = np.array(self.antennas[-4:])
            psi = np.concatenate([[0], np.cumsum(wrap(np.diff(latest_measurements)))])
            psi -= psi.mean() # removes the carrier phase
            c = np.sum(psi * np.exp(1j*antenna_angles[latest_antennas]))
            if self.c == None:
                self.c = c
            else:
                self.c = self.c + self.smoothing * (c - self.c)
            d = psi[-1]
        self.demod.append(d)
        self.idx = (self.idx + 1) % 4

    @property
    def estimate_deg(self):
        if self.c is None:
            return None
        else:
            return np.rad2deg(np.angle(self.c)) % 360

    @property
    def amplitude(self):
        return 0.0 if self.c is None else abs(self.c) / 2
    
    @property
    def phase_swing_ok(self):
        k = 2 * np.pi / self.wavelength
        return k * np.sqrt(2) < np.pi



def draw(df, ax_arena, ax_plot, wave_centers, v, history=12):

    ax_arena.clear()
    ax_plot.clear()

    bearing = df.bearing
    u = np.array([np.cos(bearing), np.sin(bearing)]) # unit vector pointing to the source
    n = np.array([-u[1], u[0]]) # unit vector perpendicular to u

    
    ax_arena.set_xlim(-5, 5)
    ax_arena.set_ylim(-5, 5)
    ax_arena.set_aspect("equal")

    ax_arena.axhline(0, color="grey", lw=1)
    ax_arena.axvline(0, color="grey", lw=1)

    ax_arena.add_patch(Circle((0, 0), 1, fill=False, ls=":", color="lightgrey"))
    
    wave_centers -= v

    for i in range(len(wave_centers)):
        distance = np.dot(wave_centers[i], u)

        if distance < -9:
            wave_centers[i] += len(wave_centers) * df.wavelength * u

    for p in wave_centers:
        ax_arena.plot([p[0] - 12*n[0], p[0] + 12*n[0]], [p[1] - 12*n[1], p[1] + 12*n[1]], color="tab:orange", alpha=0.45, lw=1.5)

    ax_arena.plot([0, 4 * u[0]], [0, 4 * u[1]], "--", color="tab:orange")
    ax_arena.plot(*(4 * u), "o", ms=10, color="tab:orange"); ax_arena.annotate("source", 4 * u, textcoords="offset points", xytext=(0, 10), ha="center")

    active = (df.idx - 1) % 4 if df.measurements else df.idx
    ax_arena.plot([0, antenna_positions[active, 0]], [0, antenna_positions[active, 1]], color="tab:blue", lw=2.5)
    for i, p in enumerate(antenna_positions):
        ax_arena.plot(*p, "o", ms=14, mfc="tab:blue" if i == active else "white", mec="tab:blue", mew=2, zorder=3)
    ax_arena.plot(0, 0, "ks", ms=8, zorder=4)

    est = df.estimate_deg
    if est is not None:
        e = np.deg2rad(est)
        ax_arena.annotate("", xy=(2.5 * np.cos(e), 2.5 * np.sin(e)), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="tab:green", lw=3))

    bearing_deg = np.rad2deg(bearing) % 360
    title = f"true: {bearing_deg:.1f}°"
    if est is not None:
        error = (bearing_deg - est + 180) % 360 - 180
        title += f"     estimated: {est:.1f}°       error: {error:.1f}°"
    ax_arena.set_title(title, fontsize=10)


    n_meas = len(df.measurements)
    lo = max(0, n_meas - history)
    steps = np.arange(lo, n_meas)
    vals = np.array(df.demod[lo:n_meas])
    ax_plot.bar(steps + .5, vals, width=.9, color="tab:blue", alpha=.4)
    if est is not None:
        x = np.linspace(lo, max(n_meas, lo + history), 400)
        ax_plot.plot(x, df.amplitude * np.cos(np.deg2rad(est) - (x - .5) * np.pi / 2), color="tab:orange", lw=2, label="fitted sine")
    for c in range((lo // 4) * 4, max(n_meas, lo + history) + 1, 4):
        ax_plot.axvline(c, ls="--", color="grey", lw=1)
    for s, a in zip(steps, df.antennas[lo:n_meas]):
        ax_plot.text(s + .5, -2.45, str(a), ha="center", fontsize=8)
    ax_plot.axhline(0, color="grey", lw=1)
    ax_plot.set_xlim(lo, max(n_meas, lo + history)); ax_plot.set_ylim(-2.6, 2.6)
    ax_plot.set_title("demodulated phase per step (dashed = switch clock, numbers = antenna index)", fontsize=9)
    ax_plot.set_ylabel("phase (rad)")
    if est is not None:
        ax_plot.legend(loc="upper right", fontsize=8)






def main():

    df = Direction_finder()
    fig, (ax_a, ax_p) = plt.subplots(1, 2, figsize=(12, 6.5), gridspec_kw=dict(width_ratios=[1, 1.3]))

    u = np.array([np.cos(df.bearing), np.sin(df.bearing)]) # unit vector pointing to the source
    v = 0.05 * u # velocity of incoming wavefronts

    wave_centers = np.array([d * u for d in np.arange(-9, 9, df.wavelength)])

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.3) # room for the sliders

    s_bearing = Slider(fig.add_axes([0.25, 0.16, 0.6, 0.03]), "bearing (deg)", 0, 360, valinit=20)
    s_wavelength = Slider(fig.add_axes([0.25, 0.12, 0.6, 0.03]), "wavelength", 2, 8, valinit=4)
    s_noise = Slider(fig.add_axes([0.25, 0.08, 0.6, 0.03]), "noise (deg)", 0, 45, valinit=5)
    s_smoothing = Slider(fig.add_axes([0.25, 0.04, 0.6, 0.03]), "smoothing", 0.02, 1, valinit=0.2)

    def rebuild_waves():
        nonlocal wave_centers, v
        u = np.array([np.cos(df.bearing), np.sin(df.bearing)])
        v = 0.05 * u
        wave_centers = np.array([d * u for d in np.arange(-9, 9, df.wavelength)])

    def change_bearing(val):
        df.set_bearing(val)
        rebuild_waves()

    def change_wavelength(val):
        df.wavelength = val
        df.reset()
        rebuild_waves()

    def change_noise(val):
        df.noise = np.deg2rad(val)

    def change_smoothing(val):
        df.smoothing = val

    s_bearing.on_changed(change_bearing)
    s_wavelength.on_changed(change_wavelength)
    s_noise.on_changed(change_noise)
    s_smoothing.on_changed(change_smoothing)

    def on_click(ev):
        if ev.inaxes is ax_a and ev.xdata is not None:
            s_bearing.set_val(np.rad2deg(np.arctan2(ev.ydata, ev.xdata)) % 360)
    fig.canvas.mpl_connect("button_press_event", on_click)

    def update(_):
        df.step()
        draw(df, ax_a, ax_p, wave_centers, v)
    anim = FuncAnimation(fig, update, interval=1000 / 20, cache_frame_data=False)
    plt.show()


if __name__ == "__main__":
    main()
