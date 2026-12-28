# TensorExtremeValuePostprocessor

!syntax description /Postprocessors/TensorExtremeValuePostprocessor

## Overview

Finds the smallest (`torch::min`) or largest (`torch::max`) entry of the buffer selected with
[!param](/Postprocessors/TensorExtremeValuePostprocessor/buffer), as chosen by
[!param](/Postprocessors/TensorExtremeValuePostprocessor/value_type) (`MIN` or `MAX`). The
parameter has no default and must be set. The search runs over each rank's owned cells (no ghost
layers) and the result is reduced over the ranks. For a buffer with component axes, all components
are searched.

## Example Input File Syntax

!listing test/tests/tensor_compute/group.i block=Postprocessors/max_c

!syntax parameters /Postprocessors/TensorExtremeValuePostprocessor

!syntax inputs /Postprocessors/TensorExtremeValuePostprocessor

!syntax children /Postprocessors/TensorExtremeValuePostprocessor
