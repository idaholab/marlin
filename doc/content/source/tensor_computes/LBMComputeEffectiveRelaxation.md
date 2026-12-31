# LBMComputeEffectiveRelaxation

!syntax description /TensorComputes/Initialize/LBMComputeEffectiveRelaxation

This compute object calculates a spatially varying effective relaxation time matrix for rarefied gas Lattice Boltzmann simulations. It accounts for slip and transitional flow regime effects through the local pore size and Knudsen number fields. It is limited to the D2Q9 lattice; any other lattice is an error.

## Overview

For rarefied gas flows the standard single relaxation time is insufficient because the mean free path of gas molecules becomes comparable to the pore size. This object computes a per-node diagonal relaxation matrix with three distinct relaxation times for the 9 moment modes of D2Q9 MRT collision:

### Shear relaxation ($\tau_s$)

Controls viscous stress relaxation with a slip-corrected form:

$$ \tau_s = \frac{1}{2} + \sqrt{\frac{6}{\pi}} \frac{d_p \cdot \text{Kn}}{1 + 2\,\text{Kn}} $$

where $d_p$ is the local pore size (in lattice units) and $\text{Kn}$ is the local Knudsen number.

### Energy flux relaxation ($\tau_q$)

Derived from second-order slip boundary theory:

$$ \tau_q = \frac{1}{2} + \frac{3 + \pi \, A_2 \, (2\tau_s - 1)^2}{8\,(2\tau_s - 1)} $$

where $A_2$ is the second-order slip coefficient, [!param](/TensorComputes/Initialize/LBMComputeEffectiveRelaxation/A2).

### Diffusion relaxation ($\tau_d$)

Based on the ratio of mean free path to the effective pore spacing:

$$ \tau_d = \frac{1}{2} + \frac{3\sqrt{3}}{8} \frac{\lambda}{dx \, (1 + 2\,\text{Kn})} $$

where $\lambda$ is the molecular mean free path, [!param](/TensorComputes/Initialize/LBMComputeEffectiveRelaxation/mfp), and $dx$ is the physical grid spacing, [!param](/TensorComputes/Initialize/LBMComputeEffectiveRelaxation/dx), both in meters.

### Relaxation matrix layout

The output buffer (`value_dimensions = Q`) stores the **inverse** of each relaxation time (i.e. $1/\tau$), the diagonal of the relaxation matrix that `LBMMRTCollision` reads per node with `is_dynamic_relaxation` (see [LBMCollisionDynamics.md]). The 9 entries per node follow the moments of the D2Q9 moment matrix of [LBMD2Q9.md]:

| Index | Moment | Value |
|-------|------|-------|
| 0 | Density $\rho$ | 1 |
| 1 | Energy $e$ | 1/1.1 |
| 2 | Energy square $\epsilon$ | 1/1.2 |
| 3 | Momentum $j_x$ | $1/\tau_d$ |
| 4 | Energy flux $q_x$ | $1/\tau_q$ |
| 5 | Momentum $j_y$ | $1/\tau_d$ |
| 6 | Energy flux $q_y$ | $1/\tau_q$ |
| 7 | Shear stress $p_{xx}$ | $1/\tau_s$ |
| 8 | Shear stress $p_{xy}$ | $1/\tau_s$ |

### Requirements

- Only the D2Q9 lattice is supported.
- The buffers [!param](/TensorComputes/Initialize/LBMComputeEffectiveRelaxation/local_pore_size) and [!param](/TensorComputes/Initialize/LBMComputeEffectiveRelaxation/local_Knudsen_number) must be provided (typically loaded from HDF5 files).
- With a binary media on the [TensorProblem.md], the solid cells are zeroed out.

The result depends only on these two buffers, so the object skips the computation while neither they nor the output buffer have changed.

## Example Input File Syntax

!listing examples/lbm/rarefied_gas/channel.i block=TensorComputes/Initialize/relaxation_matrix_init

The relaxation matrix is then passed to the MRT collision operator:

!listing examples/lbm/rarefied_gas/channel.i block=TensorComputes/Solve/collision

!syntax parameters /TensorComputes/Initialize/LBMComputeEffectiveRelaxation

!syntax inputs /TensorComputes/Initialize/LBMComputeEffectiveRelaxation

!syntax children /TensorComputes/Initialize/LBMComputeEffectiveRelaxation
