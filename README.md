
# Pseudo-Doppler Direction Finding and Triangulation

A Python simulation of a four-antenna pseudo-Doppler radio direction finder, and of three such stations locating a transmitter by triangulation.

## Contents

- [Features](#features)
- [Tech stack](#tech-stack)
- [Installation and usage](#installation-and-usage)
- [Pseudo-Doppler direction finding: the concept](#pseudo-doppler-direction-finding-the-concept)
- [Method and math](#method-and-math)
- [Triangulation](#triangulation)
- [Code overview](#code-overview)
- [Assumptions and limitations](#assumptions-and-limitations)

## Features

- Live animation of the wavefronts, the active antenna and the estimated bearing
- Plot of the demodulated phase with the fitted sine
- Sliders for bearing, wavelength, phase noise and smoothing
- Three-station triangulation with a movable transmitter and live error readouts

## Tech stack

| Component | Used for |
|---|---|
| Python 3 | Language |
| NumPy | Vector math, complex numbers, random noise, linear solver |
| Matplotlib | Plotting, animation (`FuncAnimation`), sliders, mouse events |

## Installation and usage

```bash
pip install numpy matplotlib
```

```bash
python pseudo_doppler_df.py   # single direction finder
python triangulation.py       # three stations
```

A desktop environment with an interactive Matplotlib backend is required.

```
.
├── pseudo_doppler_df.py   # direction finder class and single-station visualisation
├── triangulation.py       # stations, triangulation and visualisation
└── README.md
```

**Single direction finder:** use the sliders, or click in the left plot to set the source direction.

| Slider | Range | Default | Meaning |
|---|---|---|---|
| bearing (deg) | 0–360 | 20 | True direction to the source, counterclockwise from the +x axis |
| wavelength | 2–8 | 4 | Signal wavelength, in the same unit as the array radius (1) |
| noise (deg) | 0–45 | 5 | Standard deviation of the Gaussian phase noise |
| smoothing | 0.02–1 | 0.2 | Weight of the newest estimate (1 = no smoothing) |

**Triangulation:** click inside the plot to move the transmitter.

Note that angles are measured counterclockwise from +x (mathematical convention), not clockwise from north as compass bearings are.

## Pseudo-Doppler direction finding: the concept

When an antenna moves towards a transmitter, the received frequency rises, and when it moves away, the frequency falls. This is the Doppler effect.

Imagine one antenna moving around a circle. Its velocity towards the transmitter changes sinusoidally, so the received signal is frequency modulated at the rotation frequency. The timing (phase) of this modulation depends on the direction of the transmitter.

Spinning an antenna fast enough is impractical. A **pseudo-Doppler** direction finder instead places several fixed antennas on a circle and switches between them electronically, one at a time. This imitates a single rotating antenna. Comparing the resulting modulation with the switching clock gives the bearing.

This simulation samples the received **phase** at each antenna directly. Frequency is the time derivative of phase, so both carry the same directional information.

## Method and math

### 1. Geometry

Four antennas sit on a circle of radius $`r`$ at angles

```math
\theta_i = \frac{i\pi}{2}, \quad i = 0,1,2,3, \qquad \mathbf{p}_i = r(\cos\theta_i, \sin\theta_i)
```

The source is far away in direction $`\varphi`$, with unit vector $`\mathbf{u} = (\cos\varphi, \sin\varphi)`$. Far away means that the arriving wavefronts are effectively straight lines.

### 2. Received phase

With wavenumber $`k = 2\pi/\lambda`$, the phase at antenna $`i`$ is

```math
\phi_i = k\,\mathbf{p}_i\cdot\mathbf{u} + \phi_0 + \varepsilon_i = kr\cos(\theta_i - \varphi) + \phi_0 + \varepsilon_i
```

Here $`\phi_0`$ is the unknown carrier phase and $`\varepsilon_i \sim \mathcal{N}(0, \sigma^2)`$ is noise. The bearing $`\varphi`$ is the phase of a sinusoid over the antenna angle.

For a continuously rotating antenna, $`\theta = \omega t`$, the frequency shift would be

```math
\Delta f(t) = \frac{1}{2\pi}\frac{d\phi}{dt} = -\frac{r\omega}{\lambda}\sin(\omega t - \varphi)
```

### 3. Unwrapping

Phase is only known modulo $`2\pi`$. The program takes the four latest samples, wraps each successive difference to $`[-\pi, \pi)`$, and sums them cumulatively:

```math
\psi_0 = 0, \qquad \psi_j = \sum_{m=1}^{j} \mathrm{wrap}(\phi_m - \phi_{m-1})
```

This is correct only if the true phase difference between adjacent antennas is smaller than $`\pi`$. The largest possible difference is $`\sqrt{2}\,kr`$, so

```math
\sqrt{2}\,kr < \pi \quad\Longleftrightarrow\quad \lambda > 2\sqrt{2}\,r
```

With $`r = 1`$, the wavelength must exceed about 2.83. Noise reduces the margin further.

### 4. Removing the carrier phase

The four samples cover all four antennas, and $`\sum_i \cos(\theta_i - \varphi) = 0`$. Subtracting the mean therefore removes the unknown constant:

```math
\tilde\psi_j = \psi_j - \bar\psi = kr\cos(\theta_j - \varphi) + \varepsilon_j - \bar\varepsilon
```

### 5. Extracting the bearing

The program correlates the signal with a complex exponential (the first term of a discrete Fourier transform):

```math
c = \sum_{j=0}^{3} \tilde\psi_j\, e^{i\theta_j}
```

Without noise, writing the cosine as $`\cos x = (e^{ix} + e^{-ix})/2`$:

```math
c = \frac{kr}{2}\left(e^{-i\varphi}\sum_j e^{2i\theta_j} + \sum_j e^{i\varphi}\right) = 2kr\,e^{i\varphi}
```

The first sum is zero for these four angles. Therefore

```math
\hat\varphi = \arg(c), \qquad \text{modulation amplitude} = \frac{|c|}{2} = kr
```

### 6. Smoothing

An exponential moving average is applied to the complex value, with smoothing factor $`\alpha`$:

```math
c_{\text{smooth}} \leftarrow c_{\text{smooth}} + \alpha\,(c - c_{\text{smooth}})
```

Averaging the complex number instead of the angle avoids the jump between 359° and 0°.

### 7. Effect of noise

For small independent noise, the standard deviation of a single unsmoothed four-sample estimate is approximately

```math
\sigma_\varphi \approx \frac{\sigma}{\sqrt{2}\,kr}
```

With the defaults ($`\sigma = 5^\circ`$, $`\lambda = 4`$, $`r = 1`$) this is about 2.3°. A shorter wavelength or a larger array improves accuracy, as long as the unwrapping condition holds.

## Triangulation

### Concept

One direction finder gives only a direction, not a distance. The transmitter lies somewhere along a line from the station. With two or more stations at known positions, the transmitter is where the lines cross.

Because of noise, three or more lines rarely meet at one point. The program finds the point that is closest to all of them in the least-squares sense.

### Math

Station $`i`$ is at $`\mathbf{s}_i`$ and measures bearing $`\beta_i`$. A unit vector perpendicular to its bearing line is

```math
\mathbf{n}_i = (-\sin\beta_i, \cos\beta_i)
```

The signed distance from a point $`\mathbf{x}`$ to the line is $`\mathbf{n}_i\cdot(\mathbf{x} - \mathbf{s}_i)`$. We minimise the sum of squares:

```math
\hat{\mathbf{x}} = \arg\min_{\mathbf{x}} \sum_i \left(\mathbf{n}_i\cdot\mathbf{x} - b_i\right)^2, \qquad b_i = \mathbf{n}_i\cdot\mathbf{s}_i
```

Stacking the vectors $`\mathbf{n}_i^T`$ as rows of a matrix $`N`$ gives $`\min_{\mathbf{x}} \lVert N\mathbf{x} - \mathbf{b}\rVert^2`$. Setting the gradient to zero gives the normal equations:

```math
N^T N\,\hat{\mathbf{x}} = N^T \mathbf{b}
```

This 2×2 system is solved with `np.linalg.solve`.

### Geometry matters

- If all bearing lines are nearly parallel (for example, the transmitter is far away or in line with all stations), $`N^TN`$ is nearly singular and the position error grows large.
- An angle error $`\delta`$ (in radians) at distance $`d`$ moves the line sideways by about $`d\,\delta`$. At 500 m, 2° is about 17 m.

### In the program

1. Stations A, B and C are placed at (0, 0), (1000, 0) and (500, 1000) metres.
2. Each station's true bearing to the transmitter is computed with `arctan2`.
3. Every animation frame, each station takes four new samples and updates its estimate.
4. `triangulate` solves for the position, and the plot shows it with the distance to the true position.

## Code overview

### `pseudo_doppler_df.py`

| Name | Purpose |
|---|---|
| `wrap(x)` | Wraps angles to [−π, π) |
| `Direction_finder.step()` | Samples one antenna and updates the estimate |
| `Direction_finder.set_bearing()` | Sets a new true bearing and resets the state |
| `estimate_deg` | Estimated bearing in degrees, `None` before four samples |
| `amplitude` | Estimated modulation amplitude |
| `phase_swing_ok` | Checks the unwrapping condition (assumes r = 1) |
| `draw()`, `main()` | Visualisation and controls |

### `triangulation.py`

| Name | Purpose |
|---|---|
| `Station` | A position with its own `Direction_finder` |
| `triangulate()` | Least-squares intersection of bearing lines |
| `create_stations()` | Creates the three stations |
| `draw()` | Plots stations, bearing lines and the position estimate |

## Assumptions and limitations

**Simulation assumptions**

- Far-field source: each station sees plane waves.
- The carrier phase stays constant, so there is no frequency offset or modulation on the signal.
- No multipath, interference, antenna coupling or switching transients.
- Noise is independent Gaussian phase noise.
- The antenna array size and wavelength are independent of the station map's metre scale.

**Known limitations in the code**

- Wavelengths below about 2.83 can be selected but make the unwrapping unreliable. `phase_swing_ok` is not currently used.
- Triangulation treats bearings as full lines, so it ignores which direction along the line the station is pointing. All stations are weighted equally.
- Clicking outside the plot in `triangulation.py` is not handled and breaks the update.
