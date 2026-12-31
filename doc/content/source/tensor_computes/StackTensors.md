# StackTensors

!syntax description /TensorComputes/Solve/StackTensors

## Overview

Copies the scalar [!param](/TensorComputes/Solve/StackTensors/inputs) buffers into the components
of the output [!param](/TensorComputes/Solve/StackTensors/buffer), whose trailing axis has one
component per input (e.g. `value_dimensions = dim` for a velocity stacked from its components).
The output is written in place, ghost layers included, so it must be declared with that shape;
every input must have the output's spatial shape, and an input listed twice is an error. It is
the inverse of [SelectComponent.md].

## Example Input File Syntax

!listing test/tests/lbm/stacking.i block=TensorComputes/Initialize/u_stack

!syntax parameters /TensorComputes/Solve/StackTensors

!syntax inputs /TensorComputes/Solve/StackTensors

!syntax children /TensorComputes/Solve/StackTensors
