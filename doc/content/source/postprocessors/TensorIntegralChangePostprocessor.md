# TensorIntegralChangePostprocessor

!syntax description /Postprocessors/TensorIntegralChangePostprocessor

## Overview

Reports $\int |u - u_\text{old}|\,dV$ for the buffer $u$ selected with
[!param](/Postprocessors/TensorIntegralChangePostprocessor/buffer), where $u_\text{old}$ is its
previous state. The solver that writes the buffer moves its state between substeps, so this is the
change over the last substep (over the time step with one substep). Before the first old state
exists (in the first time step of most solvers) it reports $\int |u|\,dV$. The integral runs over
each rank's owned cells (no ghost layers) and is summed over the ranks. It is useful for detecting
a steady state, e.g. with a `Terminator`.

## Example Input File Syntax

!listing test/tests/cahnhilliard/cahnhilliard.i block=Postprocessors/delta_int_c

!syntax parameters /Postprocessors/TensorIntegralChangePostprocessor

!syntax inputs /Postprocessors/TensorIntegralChangePostprocessor

!syntax children /Postprocessors/TensorIntegralChangePostprocessor
