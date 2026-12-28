# ComputeGroup

!syntax description /TensorComputes/Solve/ComputeGroup

Combines multiple compute operators into one execution unit and applies dependency resolution among
them. Compute groups may be nested. Inputs of a group are all inputs of the members that are not
produced by any member; outputs are all members' outputs not consumed by any member. Provide the
members with [!param](/TensorComputes/Solve/ComputeGroup/computes); they are computes of the
`[TensorComputes/Solve]` block. Each member runs like any compute: the ghost layers it reads are
filled first (see [TensorProblem.md]). A group that is a solver's `root_compute` is what the solver
runs at every substep. Without a `root_compute`, the `[TensorSolver]` creates a group of all
`[TensorComputes/Solve]` computes (the solvers of a [SolverSequence.md] need one).

## JIT Tracing

ComputeGroup supports JIT (Just-In-Time) compilation of tensor operations using PyTorch's tracing
infrastructure. When enabled, sequences of compatible tensor operations are captured
into optimized computation graphs that can reduce memory usage and improve performance.

JIT tracing is controlled by the [!param](/TensorComputes/Solve/ComputeGroup/enable_jit) parameter
(off by default). Operations that cannot be JIT traced (such as random number generation or
iterative solvers) and computes that read ghost layers (whose halo exchange cannot be traced) are
automatically detected, and the execution is split into traced and non-traced segments.

For detailed information about JIT tracing, see [JIT Tracing System](jit_tracing.md).

## Example Input File Syntax

!listing test/tests/tensor_compute/group.i block=TensorComputes/Solve/group

!syntax parameters /TensorComputes/Solve/ComputeGroup

!syntax inputs /TensorComputes/Solve/ComputeGroup

!syntax children /TensorComputes/Solve/ComputeGroup
