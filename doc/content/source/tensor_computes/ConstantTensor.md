# ConstantTensor

!syntax description /TensorComputes/Solve/ConstantTensor

`ConstantTensor` and `ConstantReciprocalTensor` set a tensor to constant values in real space and
reciprocal space respectively.

## Overview

`ConstantTensor` fills the [!param](/TensorComputes/Solve/ConstantTensor/buffer) in place, ghost
layers included, each time it runs. [!param](/TensorComputes/Solve/ConstantTensor/values) is one
constant for every entry, or one constant per component of the buffer's trailing axis, e.g. one
per velocity component. Each entry is a number or the name of a
[constant](syntax/TensorComputes/index.md).

`ConstantReciprocalTensor` builds a reciprocal space tensor from
[!param](/TensorComputes/Solve/ConstantReciprocalTensor/real) and
[!param](/TensorComputes/Solve/ConstantReciprocalTensor/imaginary).

## Example Input File Syntax

!listing test/tests/neml2/scalar.i block=TensorComputes/Initialize/A

!listing test/tests/lbm/channel2D.i block=TensorComputes/Initialize/initial_velocity

!syntax parameters /TensorComputes/Solve/ConstantTensor

!syntax inputs /TensorComputes/Solve/ConstantTensor

!syntax children /TensorComputes/Solve/ConstantTensor
