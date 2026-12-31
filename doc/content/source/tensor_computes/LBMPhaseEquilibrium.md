# LBMPhaseEquilibrium

!syntax description /TensorComputes/Solve/LBMPhaseEquilibrium

## Overview

Computes the equilibrium distribution of a phase field (or of any scalar the velocity advects),
the first-order equilibrium of the lattice,

!equation
h_i^{eq} = w_i\, \phi \left(1 + \frac{\mathbf{e}_i \cdot \mathbf{u}}{c_s^2}\right),

with the order parameter $\phi$ ([!param](/TensorComputes/Solve/LBMPhaseEquilibrium/phi)), the
velocity $\mathbf{u}$ ([!param](/TensorComputes/Solve/LBMPhaseEquilibrium/velocity), of which the
first `dim` components are used) and the weights $w_i$, velocities $\mathbf{e}_i$ and sound speed
$c_s^2 = 1/3$ of the [`[Lattice]`](syntax/Lattice/index.md).

## Example Input File Syntax

!listing test/tests/lbm/phase.i block=TensorComputes/Initialize/h_eq_init

!syntax parameters /TensorComputes/Solve/LBMPhaseEquilibrium

!syntax inputs /TensorComputes/Solve/LBMPhaseEquilibrium

!syntax children /TensorComputes/Solve/LBMPhaseEquilibrium
