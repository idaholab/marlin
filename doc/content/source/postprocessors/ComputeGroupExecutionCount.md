# ComputeGroupExecutionCount

!syntax description /Postprocessors/ComputeGroupExecutionCount

## Overview

Returns the number of times the [ComputeGroup.md] named by
[!param](/Postprocessors/ComputeGroupExecutionCount/compute_group) has executed its
`computeBuffer()` method, counted from the start of the run. A solver runs its root compute, and
the compute groups in it, once per substep (an iterative solver also once per iteration), so with
a non-iterative solver such a group's count grows by the number of substeps every time step. This
is useful for debugging and verifying that a group of tensor computes runs the expected number of
times during a solve.

The group must be a compute group under `[TensorComputes/Solve]` (a block there without a `type`
is a compute group). The default `root` is only a name: an input without a group of that name
needs to set [!param](/Postprocessors/ComputeGroupExecutionCount/compute_group). The root compute
the solver generates when no `root_compute` is given is named `automatic_root_compute`.

## Example Input File Syntax

In the test below, `root` is the compute group under `[TensorComputes/Solve]`, and the solver
takes 10 substeps per time step.

!listing test/tests/postprocessors/postprocessors.i block=TensorComputes/Solve Postprocessors/count

!syntax parameters /Postprocessors/ComputeGroupExecutionCount

!syntax inputs /Postprocessors/ComputeGroupExecutionCount

!syntax children /Postprocessors/ComputeGroupExecutionCount
