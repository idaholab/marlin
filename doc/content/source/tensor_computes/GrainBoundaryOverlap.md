# GrainBoundaryOverlap

!syntax description /TensorComputes/Solve/GrainBoundaryOverlap

## Overview

Computes the overlap of the order parameters

\begin{equation}
b = \sum_{i \ne j} \eta_i \eta_j = \Big(\sum_i \eta_i\Big)^2 - \sum_i \eta_i^2,
\end{equation}

where the sum runs over all ordered pairs. It is zero inside the grains, where a single order
parameter is non-zero, and positive where interfaces overlap: 0.5 in the middle of a boundary
between two grains whose order parameters sum to one, and larger at triple and higher order
junctions. The order parameters are accumulated one at a time, so no stacked copy of all order
parameters is needed.

Set [!param](/TensorComputes/Solve/GrainBoundaryOverlap/grain_tracker) to compute the field after
the `GrainTracker` has remapped grains.

## Example Input File Syntax

!listing test/tests/grain_tracker/grain_output_fields.i block=TensorComputes/Postprocess/overlap

!syntax parameters /TensorComputes/Solve/GrainBoundaryOverlap

!syntax inputs /TensorComputes/Solve/GrainBoundaryOverlap

!syntax children /TensorComputes/Solve/GrainBoundaryOverlap
