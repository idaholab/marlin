# MooseFunctionTensor

!syntax description /TensorComputes/Solve/MooseFunctionTensor

## Overview

Evaluates a MOOSE `Function` on the domain and writes the values into the target buffer. Select
the output with [!param](/TensorComputes/Solve/MooseFunctionTensor/buffer) and provide the function
object name via [!param](/TensorComputes/Solve/MooseFunctionTensor/function).

The function is evaluated at the cell centers of the cells this rank owns, at the compute's
(substep) time, one point at a time on the CPU; the compute is not JIT traced. The result is a
scalar field. Its ghost cells are zero until they are filled for a compute that reads them (see
[TensorProblem.md]).

## Example Input File Syntax

!listing test/tests/tensor_compute/rotating_grain_secant.i block=TensorComputes/Initialize

!syntax parameters /TensorComputes/Solve/MooseFunctionTensor

!syntax inputs /TensorComputes/Solve/MooseFunctionTensor

!syntax children /TensorComputes/Solve/MooseFunctionTensor
