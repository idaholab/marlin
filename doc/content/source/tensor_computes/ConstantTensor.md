# ConstantTensor

!syntax description /TensorComputes/Solve/ConstantTensor

`ConstantTensor` and `ConstantReciprocalTensor` set a tensor to constant values in real space and
reciprocal space respectively.

## Overview

`ConstantTensor` fills the [!param](/TensorComputes/Solve/ConstantTensor/buffer) in place, ghost
layers included, each time it runs. [!param](/TensorComputes/Solve/ConstantTensor/values) is one
constant for every entry (the default is `0`), or one constant per component of the buffer's
trailing axis, e.g. one per velocity component. Several values need a buffer with one trailing
axis after the spatial ones, of the same size as the list (e.g. `value_dimensions = dim`);
otherwise the compute stops with an error. Each entry is a number or the name of a constant
declared with [!param](/Problem/TensorProblem/scalar_constant_names) in the [TensorProblem.md].

`ConstantReciprocalTensor` builds a complex tensor of the reciprocal grid's shape from
[!param](/TensorComputes/Solve/ConstantReciprocalTensor/real) and
[!param](/TensorComputes/Solve/ConstantReciprocalTensor/imaginary) (each a number or a constant
name, default `0`).

## Example Input File Syntax

!listing test/tests/neml2/scalar.i block=TensorComputes/Initialize/A

!listing test/tests/lbm/channel2D.i block=TensorComputes/Initialize/initial_velocity

!listing test/tests/cahnhilliard/cahnhilliard_explicit.i block=TensorComputes/Initialize/dc_dt_bar_IC

!syntax parameters /TensorComputes/Solve/ConstantTensor

!syntax inputs /TensorComputes/Solve/ConstantTensor

!syntax children /TensorComputes/Solve/ConstantTensor
