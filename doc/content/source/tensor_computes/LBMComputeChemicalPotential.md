# LBMComputeChemicalPotential

!syntax description /TensorComputes/Solve/LBMComputeChemicalPotential

## Overview

Computes the chemical potential of the double-well free energy of a phase field $\phi$ for the
phase-field lattice Boltzmann model,

!equation
\mu = \frac{48 \sigma}{D}\, \phi (\phi - 1) \left(\phi - \frac{1}{2}\right) - \frac{3}{2} \sigma D\, \nabla^2 \phi,

with the order parameter $\phi$ ([!param](/TensorComputes/Solve/LBMComputeChemicalPotential/phi)),
its Laplacian ([!param](/TensorComputes/Solve/LBMComputeChemicalPotential/laplacian_phi), e.g. from
an `IsotropicLaplacian`, see [LaplacianOperator.md]), the interface thickness $D$ in lattice units
([!param](/TensorComputes/Solve/LBMComputeChemicalPotential/thickness)) and the surface tension
$\sigma$ ([!param](/TensorComputes/Solve/LBMComputeChemicalPotential/sigma)). `thickness` and
`sigma` are numbers or names of scalar constants of the [TensorProblem.md]. The result feeds
[LBMComputeSurfaceForces.md].

## Example Input File Syntax

!listing test/tests/lbm/phase.i block=TensorComputes/Solve/potential

!syntax parameters /TensorComputes/Solve/LBMComputeChemicalPotential

!syntax inputs /TensorComputes/Solve/LBMComputeChemicalPotential

!syntax children /TensorComputes/Solve/LBMComputeChemicalPotential
