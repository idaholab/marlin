# NEML2GradientVector

!syntax description /TensorComputes/Solve/NEML2GradientVector

NEML2GradientVector computes the spatial gradient of a scalar buffer and returns a vector buffer with the three components $(\partial_x u, \partial_y u, \partial_z u)$ along its last axis, the layout of a NEML2 vector, for use as an input of a [NEML2TensorCompute.md]. When [!param](/TensorComputes/Solve/NEML2GradientVector/input_is_reciprocal) `= true`, the input is treated as already in reciprocal space.

## Overview

The gradient is computed spectrally using FFTs as

\begin{equation}
\nabla u = \mathcal{F}^{-1}\{ i \, \mathbf{k} \, \mathcal{F}\{u\}\}.
\end{equation}

In 2D/1D, the unused components are zero. The result is the same as that of `SpectralGradient`
([GradientOperator.md]) with `components = 3`.

The object requires Marlin built with NEML2; otherwise it is an error.

## Example Input File Syntax

!listing test/tests/typed_tensors/gradient.i block=TensorComputes/Initialize

!syntax parameters /TensorComputes/Solve/NEML2GradientVector

!syntax inputs /TensorComputes/Solve/NEML2GradientVector

!syntax children /TensorComputes/Solve/NEML2GradientVector
