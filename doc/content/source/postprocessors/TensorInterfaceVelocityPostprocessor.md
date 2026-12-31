# TensorInterfaceVelocityPostprocessor

!syntax description /Postprocessors/TensorInterfaceVelocityPostprocessor

## Overview

Computes a characteristic interface velocity from the change of a phase field $u$, selected with
[!param](/Postprocessors/TensorInterfaceVelocityPostprocessor/buffer), useful in phase-field
flows. For each direction $i$ the velocity component is the ratio of the time derivative to the
spatial derivative of $u$, and the postprocessor reports the largest magnitude over the cells:

!equation
v = \max_{\text{cells}} \sqrt{\sum_i v_i^2}, \qquad
v_i = \begin{cases} \dfrac{(u - u_\text{old})/\Delta t}{\partial_i u} & |\partial_i u| > \epsilon \\
0 & \text{otherwise} \end{cases}

Here $u_\text{old}$ is the previous state of the buffer, $\Delta t$ the time step size, and
$\partial_i u$ the spectral derivative (computed with an FFT of $u$). For a buffer that a solver
advances over several substeps, $u_\text{old}$ is the state of the previous substep while
$\Delta t$ is still the full time step. Before the first old state exists (in the first time step)
the postprocessor reports zero. For an interface normal to a coordinate axis, $v$ is the interface
speed; for an oblique interface, every direction with a gradient above the threshold adds a
component, and $v$ exceeds the interface speed.

The threshold is fixed at $\epsilon = 10^{-3}$: the
[!param](/Postprocessors/TensorInterfaceVelocityPostprocessor/gradient_threshold) parameter is
currently not used. The maximum is taken over the rank's local buffer and is not reduced over the
MPI ranks.

## Example Input File Syntax

!listing test/tests/postprocessors/interface_velocity.i block=Postprocessors/v

!syntax parameters /Postprocessors/TensorInterfaceVelocityPostprocessor

!syntax inputs /Postprocessors/TensorInterfaceVelocityPostprocessor

!syntax children /Postprocessors/TensorInterfaceVelocityPostprocessor
