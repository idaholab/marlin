# LBMComputeDensity

!syntax description /TensorComputes/Solve/LBMComputeDensity

## Overview

Sums a distribution over its directions, the zeroth moment

!equation
\rho(\mathbf{x}) = \sum_i f_i(\mathbf{x}),

with $f$ the [!param](/TensorComputes/Solve/LBMComputeDensity/f) buffer. Depending on the
physics this is the density, a temperature, the order parameter of a phase field or any other
scalar the distribution carries. With a binary media on the [TensorProblem.md], the cells whose
media value is in [!param](/TensorComputes/Solve/LBMComputeDensity/solid_values) (by default the
solid cells) are set to zero.

## Example Input File Syntax

!listing!
[TensorComputes]
  [Solve]
    [rho]
      type = LBMComputeDensity
      buffer = rho
      f = f
    []
  []
[]
!listing-end!

!syntax parameters /TensorComputes/Solve/LBMComputeDensity

!syntax inputs /TensorComputes/Solve/LBMComputeDensity

!syntax children /TensorComputes/Solve/LBMComputeDensity
