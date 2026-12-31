# DeAliasingTensor

!syntax description /TensorComputes/Solve/DeAliasingTensor

## Overview

Creates a spectral de-aliasing filter $\sigma(\mathbf{k})$ in reciprocal space. The object only
creates the filter: the input multiplies it onto a reciprocal-space term element-wise, with a
[ParsedCompute.md] as in the example below, or through the `dealiasing` parameter of
[FCCPFCNonlinear.md]. The filter depends on the grid only, so it is usually computed once, under
`[TensorComputes/Initialize]`.

With $k_{i,\max}$ the largest $|k_i|$ on axis $i$ ($\pi / \Delta x_i$ for an even number of grid
points), [!param](/TensorComputes/Solve/DeAliasingTensor/method) selects one of two filters.
`SHARP` is the two-thirds rule, which zeros the high-frequency modes:

!equation
\sigma(\mathbf{k}) = \begin{cases}
0, & \text{if } |k_i| > \tfrac{2}{3} k_{i,\max} \text{ on any axis } i, \\
1, & \text{otherwise.}
\end{cases}

`HOULI` is the Hou-Li exponential filter, which damps high-frequency content smoothly:

!equation
\sigma(\mathbf{k}) = \exp\left(-\alpha \sum_i \left( \frac{|k_i|}{k_{i,\max}} \right)^{p} \right),

with the exponent $p$ ([!param](/TensorComputes/Solve/DeAliasingTensor/p)) and the pre-factor
$\alpha$ ([!param](/TensorComputes/Solve/DeAliasingTensor/alpha)), which control the sharpness
and the strength of the damping.

## Example Input File Syntax

!listing test/tests/anisotropic_grain_growth/sigma3_circular_grain.i block=TensorComputes/Initialize/smooth TensorComputes/Solve/NL_gr0_smooth

!syntax parameters /TensorComputes/Solve/DeAliasingTensor

!syntax inputs /TensorComputes/Solve/DeAliasingTensor

!syntax children /TensorComputes/Solve/DeAliasingTensor

