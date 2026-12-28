# AdvectionOperator

!syntax description /TensorComputes/Solve/UpwindAdvection

## Overview

`UpwindAdvection` computes `factor` times $-\nabla\cdot(\mathbf{u}T)$ in real space (it requires
`parallel_mode = REAL_SPACE`), for a field $T$
([!param](/TensorComputes/Solve/UpwindAdvection/input)) carried by a cell-centered velocity
$\mathbf{u}$ ([!param](/TensorComputes/Solve/UpwindAdvection/velocity), a buffer with
`value_dimensions = dim`, such as the velocity of a lattice Boltzmann flow; a velocity without
at least `dim` components along its last axis is an error). It is written in finite-volume flux
form, as the difference of the fluxes through the faces of each cell:

!equation
\left[-\nabla\cdot(\mathbf{u}T)\right]_i = -\sum_{d}
\frac{F_{i+\frac12} - F_{i-\frac12}}{h_d},
\qquad F_{i+\frac12} = u_{i+\frac12}\, T_{\mathrm{up}},

where $u_{i+\frac12}$ is the mean of the two cells' velocity components normal to the face and
$T_{\mathrm{up}}$ the face value from the cell it comes from (upwinding, see
[Limiters](#limiters)). The flux form
conserves $T$ exactly: what leaves one cell enters its neighbor. The sign makes the output the
right-hand side of $\partial T/\partial t + \nabla\cdot(\mathbf{u}T) = \ldots$, so it can be
used directly as the [!param](/TensorSolver/ImplicitFDSolver/source) of an
[ImplicitFDSolver.md] (implicit diffusion, explicit advection) or as the `time_derivative` of a
`RealSpaceForwardEuler`.

The operator is explicit only, with the upwind Courant limit
$\Delta t \sum_d |u_d| / h_d \le 1$ (at $u\Delta t/h = 1$ along one axis it moves $T$ exactly one
cell per step).

### Limiters id=limiters

With [!param](/TensorComputes/Solve/UpwindAdvection/limiter) `= none` (the default) the face
value is the upwind cell's own, $T_{\mathrm{up}} = T_i$ for a flow from cell $i$: first order,
with a numerical diffusion of $|u| h (1 - u\Delta t/h) / 2$. Where that is comparable to the
physical diffusivity (a cell Péclet number $|u| h / \alpha$ of order one or more) it smears thin
layers and plumes.

A limiter gives a second-order face value, extrapolated from the upwind cell along its limited
slope $s_i$,

!equation
T_{\mathrm{up}} = T_i \pm \frac{1 - |C|}{2}\, s_i, \qquad C = \frac{u_{i+\frac12}\Delta t}{h_d},

with $\Delta t$ the step of the running solve and the sign toward the face. The factor $1 - |C|$
is the Lax-Wendroff correction of the forward Euler step the explicit term is taken with (the
`source` of an [ImplicitFDSolver.md], a `RealSpaceForwardEuler`), which cancels its leading
anti-diffusion. The slope is limited from the differences $a = T_i - T_{i-1}$ and
$b = T_{i+1} - T_i$ to the cell's neighbors:

| `limiter` | $s_i$ where $a b > 0$ (else $0$) |
| - | - |
| `minmod` | $\mathrm{sign}(a) \min(\lvert a\rvert, \lvert b\rvert)$ |
| `van_leer` | $2 a b / (a + b)$ |
| `mc` | $\mathrm{sign}(a) \min(2\lvert a\rvert, 2\lvert b\rvert, \lvert a + b\rvert / 2)$ |

ordered from the most to the least diffusive. All three are exact for a linear profile and total
variation diminishing (no new extrema) for a flow along an axis up to $|C| = 1$; for a flow at
an angle keep $\Delta t \sum_d |u_d| / h_d \le 1/2$. At an extremum the slope is zero and the
scheme is first order there. The difference across a face with no flux (a wall, a solid face)
counts as zero.

Along an axis the scheme converges at second order: for one period of a sine on 32, 64 and 128
cells the mean error of `van_leer` falls from 0.015 to 0.0037 and 0.0009, against 0.15, 0.084 and
0.044 without a limiter. For a flow at an angle the cross term $u_x u_y \Delta t\,
\partial_x\partial_y T$ of forward Euler, which no face-by-face correction holds, keeps the error
first order in time, at about a third of that of first-order upwinding (the test
`test/tests/advection/limited.i`).

The limited slopes of the halo cells come from the ranks that own them: the operator writes the
owned cells' slopes to a buffer per axis (named after the operator, `<name>_slope_x` and so on),
exchanges its halo and only then forms the face values. The scheme so needs one ghost layer of
$T$, as a lattice Boltzmann grid provides.

### Solids

With a media buffer on the problem ([!param](/Problem/TensorProblem/binary_media)), a face next
to a solid cell (media $= 0$) has no flux, whatever the velocity there. A solid then keeps its
$T$ under advection alone, and diffusion (e.g. a [DivGradOperator.md] with a different
conductivity in the solid) is the only exchange across a solid-fluid face, as in conjugate heat
transfer. The media must be final once the initial conditions have run.

### Domain faces

A periodic axis wraps around. A non-periodic domain face is a wall with no flux unless it is
listed in [!param](/TensorComputes/Solve/UpwindAdvection/open_boundaries). On an open face the
face velocity is the boundary cell's own:

- where it points into the domain (inflow), the flux carries the face value of $T$ from its
  boundary condition, the mean of the ghost and the boundary cell (the value of a
  [TensorDirichletBC.md]);
- where it points out (outflow), the flux carries the boundary cell's face value, so the face
  needs no particular condition (a [TensorNeumannBC.md] keeps the diffusion flux there zero).

Every open face needs a boundary condition on $T$, as does every other non-periodic face, since
the operator reads $T$ with one ghost layer (on a wall the ghost value is not used). Listing a
periodic face or a face beyond the domain's dimension is an error. Walls are listed separately
from the velocity's own boundary conditions on purpose: next to a half-way bounce-back wall the
lattice Boltzmann velocity of the boundary cell is small but not zero, and would leak a flux.

## Example Input File Syntax

The Graetz problem, a parabolic channel flow heated through its inlet, with implicit diffusion
and the advection as the explicit source:

!listing test/tests/advection/graetz.i block=TensorComputes/Solve TensorSolver

!syntax parameters /TensorComputes/Solve/UpwindAdvection

!syntax inputs /TensorComputes/Solve/UpwindAdvection

!syntax children /TensorComputes/Solve/UpwindAdvection
