from pseudo_doppler_df import Direction_finder, wrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class Station:
    def __init__(self, name, pos, noise_deg=5.0, wavelength=4.0, seed=None):
        self.name = name
        self.pos = np.asarray(pos, float)
        self.df = Direction_finder(wavelength, 0.0, noise_deg, seed=seed)

    def set_df_bearing(self, emitter):
        direction = np.asarray(emitter, float) - self.pos
        self.df.set_bearing(np.rad2deg(np.arctan2(direction[1], direction[0])))

    def run(self, laps=1):
        for _ in range(4 * laps):
            self.df.step()

    @property
    def true_bearing(self):
        return self.df.bearing


def triangulate(positions, bearings):
    # positions = np.asarray(positions, float)
    # bearings = np.asarray(bearings, float)
    n = np.stack([-np.sin(bearings), np.cos(bearings)], axis=1) # each row is the transpose of a vector perpendicular to the direction of the source
    b = np.sum(positions * n, axis=1) # b_i = p_i * n_i
    return np.linalg.solve(n.T @ n, n.T @ b) # solves the normal equation, result is the point that minimizes the distances to all three lines


def get_fix(stations):
    if any(s.df.bearing is None for s in stations):
        return None, np.empty((0, 2))
    pos = np.array([s.pos for s in stations])
    brg = np.deg2rad([s.df.estimate_deg for s in stations])
    return triangulate(pos, brg)

def create_stations(size):
    pos = [(0, 0), (size, 0), (size/2, size)]
    return [Station(name, position) for _, (name, position) in enumerate(zip("ABC", pos))]



def draw(ax, size, stations, emitter, estimate):
    ax.clear()
    ax.set_xlim(-0.25*size, 1.25*size)
    ax.set_ylim(-0.25*size, 1.25*size)
    ax.set_aspect("equal")
    ax.grid(alpha=0.5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    info_box = []

    pos = np.array([s.pos for s in stations])
    for p, s, color in zip(pos, stations, ["blue", "purple", "brown"]):
        ax.plot(*p, "^", ms=10, color=color)
        ax.annotate(s.name, s.pos, color=color, textcoords="offset points", xytext=(-10, 10), weight="bold")
        ax.plot([p[0], emitter[0]], [p[1], emitter[1]], ":", color="grey")
        u = np.array([np.cos(np.deg2rad(s.df.estimate_deg)), np.sin(np.deg2rad(s.df.estimate_deg))])
        ax.plot([p[0], p[0] + 3*size * u[0]], [p[1], p[1] + 3*size * u[1]], color=color)
        info_box.append(f"{s.name}: true: {np.rad2deg(s.true_bearing):.1f}° estimated: {s.df.estimate_deg:.1f}° error: {np.rad2deg(wrap(s.true_bearing-np.deg2rad(s.df.estimate_deg))):.1f}°")
    
    ax.plot(*emitter, "*", ms=10, color="red", label="emitter")

    if estimate is not None:
        ax.plot(*estimate, "x", ms=10, mew=3, color="green", label="triangulation estimate")
        info_box.append(f"position error: {np.linalg.norm(estimate - emitter):.1f} m")
    else:
        info_box.append("no fix")

    ax.legend(loc="upper right", fontsize=8)
    ax.text(0.01, 0.01, "\n".join(info_box), transform=ax.transAxes, fontsize=8, va="bottom", family="monospace",
            bbox=dict(fc="white", ec="0.8", alpha=.85))
    ax.set_title("Triangulation with three pseudo doppler df stations\nClick to change emitter location", fontsize=9)

    


fig, ax = plt.subplots(figsize=(8.5, 7))
size = 1000
stations = create_stations(1000)
emitter = np.array([350, 450])
for s in stations:
    s.set_df_bearing(emitter)
state = {"emitter": emitter}

def on_click(event):
    state["emitter"]= np.array([event.xdata, event.ydata])
    for s in stations:
        s.set_df_bearing(state["emitter"])
fig.canvas.mpl_connect("button_press_event", on_click)

def update(_):
        for s in stations:
            s.run(1)
        draw(ax, size, stations, state["emitter"], triangulate(np.array([s.pos for s in stations]), np.deg2rad([s.df.estimate_deg for s in stations])))
anim = FuncAnimation(fig, update, interval=100, cache_frame_data=False)
plt.show()











"""emitter = np.array([350, 450])
stations = create_stations(1000)
for station in stations:
    station.set_df_bearing(emitter)

for _ in range(100):
    for station in stations:
        station.run(1)

    pos = np.array([s.pos for s in stations])
    bear = np.deg2rad([s.df.estimate_deg for s in stations])
    print(triangulate(pos, bear))"""


