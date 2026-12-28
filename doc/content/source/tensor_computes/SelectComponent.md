# SelectComponent

!syntax description /TensorComputes/Solve/SelectComponent

## Overview

Copies component [!param](/TensorComputes/Solve/SelectComponent/component) (0 for $x$, 1 for $y$,
2 for $z$) of the vector buffer [!param](/TensorComputes/Solve/SelectComponent/input) into the
scalar [!param](/TensorComputes/Solve/SelectComponent/buffer), so that a component can be used
where a scalar buffer is read, e.g. in a [ParsedCompute.md] expression. It is the inverse of
[StackTensors.md]. The copy includes the ghost layers. The input must have one trailing axis
after the spatial ones, with an entry for `component`; otherwise the compute stops with an error.

## Example Input File Syntax

The axial velocity of a lattice Boltzmann flow, for the advected heat through a channel's
outlet:

!listing test/tests/coupling/conjugate_counterflow.i block=TensorComputes/Postprocess/ux_compute

!syntax parameters /TensorComputes/Solve/SelectComponent

!syntax inputs /TensorComputes/Solve/SelectComponent

!syntax children /TensorComputes/Solve/SelectComponent
