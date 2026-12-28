# AnisotropyTorque

!syntax description /TensorComputes/Solve/AnisotropyTorque

`AnisotropyTorque` computes the anisotropy torque by summing FFT gradient components of a vector-valued `dmu_dn` field multiplied by a scalar weighting field `g`.

## Overview

The object expects:

- [!param](/TensorComputes/Solve/AnisotropyTorque/dmu_dn): a real-space vector buffer with trailing component dimension `3`, such as the `dsigma_dgrad_grain1` output of [PairwiseAnisotropicGBEnergy.md]
- [!param](/TensorComputes/Solve/AnisotropyTorque/g): a real-space scalar buffer with the same spatial shape

Any other shape is an error. Over the $d$ axes of the domain it computes

!equation
\tau = \sum_{i=0}^{d-1} \partial_i \left( \frac{\partial \mu}{\partial n_i}\, g \right),

so the components of `dmu_dn` beyond the domain's dimension are ignored. Each derivative is
spectral, $\partial_i f = \mathcal{F}^{-1}\{ i k_i \mathcal{F}\{f\}\}$, as in `SpectralGradient`
([GradientOperator.md]), and the result is written in real space.

## Example Input File Syntax

!listing test/tests/anisotropic_grain_growth/sigma3_circular_grain.i block=TensorComputes/Solve/torque_01_gr0

!syntax parameters /TensorComputes/Solve/AnisotropyTorque

!syntax inputs /TensorComputes/Solve/AnisotropyTorque

!syntax children /TensorComputes/Solve/AnisotropyTorque
