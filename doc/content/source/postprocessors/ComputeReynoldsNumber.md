# ComputeReynoldsNumber

!syntax description /UserObjects/ComputeReynoldsNumber

## Overview

Computes the Reynolds number of a lattice Boltzmann flow from the speed buffer selected with
[!param](/Postprocessors/ComputeReynoldsNumber/buffer):

!equation
\text{Re} = \frac{\bar U D}{\nu}, \qquad \nu = \frac{\tau - 1/2}{\sqrt{3}},

where $\bar U$ is the mean of all entries of the buffer, $D$ the characteristic length given by
[!param](/Postprocessors/ComputeReynoldsNumber/diameter), and $\tau$ the relaxation time given by
[!param](/Postprocessors/ComputeReynoldsNumber/tau). Both parameters take a number or the name of
a scalar constant declared with [!param](/Problem/TensorProblem/scalar_constant_names). The mean
runs over the rank's whole local buffer, including its ghost layers (every buffer of a lattice
Boltzmann problem carries one ghost layer) and the solid cells, and it is not reduced over the MPI
ranks.

## Example Input File Syntax

!listing examples/lbm/Karman-vortex/cylinder.i block=Postprocessors/reynolds

!syntax parameters /UserObjects/ComputeReynoldsNumber

!syntax inputs /UserObjects/ComputeReynoldsNumber

!syntax children /UserObjects/ComputeReynoldsNumber
