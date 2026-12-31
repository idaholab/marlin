# FFTGradientSquare

!syntax description /TensorComputes/Solve/FFTGradientSquare

## Overview

Computes the squared magnitude of the gradient of a field $c$
([!param](/TensorComputes/Solve/FFTGradientSquare/input)) with spectral derivatives, times a
prefactor $f$ ([!param](/TensorComputes/Solve/FFTGradientSquare/factor)):

!equation
f\, |\nabla c|^2 = f \sum_{i=0}^{d-1} \left( \mathcal{F}^{-1}\{ i k_i\, \mathcal{F}\{c\} \} \right)^2,

summed over the $d$ axes of the domain. Each gradient component takes one inverse transform, and
the result, written to [!param](/TensorComputes/Solve/FFTGradientSquare/buffer), is in real
space. With [!param](/TensorComputes/Solve/FFTGradientSquare/input_is_reciprocal) `= true` the
input is already in reciprocal space, which saves the forward transform.

## Example Input File Syntax

The test compares $|\nabla (\sin x + \sin y + \sin z)|^2$ with $\cos^2 x + \cos^2 y + \cos^2 z$:

!listing test/tests/gradient/gradient_square.i block=TensorComputes/Initialize

!syntax parameters /TensorComputes/Solve/FFTGradientSquare

!syntax inputs /TensorComputes/Solve/FFTGradientSquare

!syntax children /TensorComputes/Solve/FFTGradientSquare
